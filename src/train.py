"""Entraînement du modèle de diffusion.

Utilisation (Colab) :
    !python -m src.train --config configs/fmnist_5classes.yaml --out /content/drive/MyDrive/diffusion/run1

Fonctionnalités :
    - EMA des poids (meilleure qualité d'échantillonnage)
    - précision mixte (AMP) sur GPU
    - reprise automatique depuis le dernier checkpoint (utile si Colab se déconnecte)
    - budget de temps maximal (train.max_minutes)
    - historique des pertes + grilles d'échantillons à chaque sauvegarde
"""
import argparse
import copy
import csv
import json
import os
import time

import torch

from .data import get_class_names, get_loader
from .diffusion import build_diffusion
from .model import build_model
from .utils import count_params, get_device, gpu_memory_mb, load_config, save_grid, set_seed


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


def save_checkpoint(path, model, ema, opt, scaler, epoch, step, cfg):
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.shadow.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "step": step,
            "cfg": cfg,
        },
        path,
    )


def load_model_for_inference(ckpt_path, device=None, use_ema=True):
    """Charge un modèle entraîné et sa config. Retourne (model, diffusion, cfg)."""
    device = device or get_device()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["ema"] if use_ema else ck["model"])
    model.eval()
    return model, build_diffusion(cfg, device), cfg


def train(cfg: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    tc = cfg["train"]

    loader = get_loader(cfg, train=True)
    model = build_model(cfg).to(device)
    diffusion = build_diffusion(cfg, device)
    ema = EMA(model, tc["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    use_amp = device.type == "cuda" and tc.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Device : {device} | images : {len(loader.dataset)} | classes : {get_class_names(cfg)}")
    print(f"Paramètres du U-Net : {count_params(model) / 1e6:.2f} M")

    ckpt_path = os.path.join(out_dir, "last.pt")
    start_epoch, step = 0, 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        print(f"Reprise depuis l'époque {start_epoch} (pas {step})")

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    hist_path = os.path.join(out_dir, "history.csv")
    if not os.path.exists(hist_path):
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "step", "loss", "lr", "epoch_seconds", "gpu_mem_mb"])

    k = cfg["data"]["num_classes"]
    shape = (cfg["data"]["channels"], cfg["data"]["img_size"], cfg["data"]["img_size"])
    y_vis = torch.arange(k).repeat_interleave(8)  # 8 images par classe
    t_start = time.time()
    max_sec = tc.get("max_minutes", 1e9) * 60

    for epoch in range(start_epoch, tc["epochs"]):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lr = tc["lr"] * min(1.0, (step + 1) / tc.get("warmup_steps", 500))
            for gparam in opt.param_groups:
                gparam["lr"] = lr
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = diffusion.loss(model, x, y, p_uncond=tc["p_uncond"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            tot += loss.item()
            nb += 1
            step += 1

        dt = time.time() - t0
        mean_loss = tot / max(nb, 1)
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, step, f"{mean_loss:.5f}", f"{lr:.2e}", f"{dt:.1f}", f"{gpu_memory_mb():.0f}"])
        print(f"Époque {epoch + 1:3d}/{tc['epochs']} | perte {mean_loss:.4f} | {dt:.0f}s | GPU {gpu_memory_mb():.0f} Mo")

        last = epoch == tc["epochs"] - 1
        over_budget = time.time() - t_start > max_sec
        if (epoch + 1) % tc["save_every"] == 0 or last or over_budget:
            save_checkpoint(ckpt_path, model, ema, opt, scaler, epoch, step, cfg)
            imgs = diffusion.sample(ema.shadow, len(y_vis), shape, y=y_vis, method="ddim", steps=50, guidance=2.0, seed=0)
            save_grid(imgs, os.path.join(out_dir, "samples", f"epoch_{epoch + 1:03d}.png"), nrow=8)
        if over_budget:
            print(f"Budget de {tc['max_minutes']} min atteint : arrêt (relancer pour reprendre).")
            break

    print(f"Terminé en {(time.time() - t_start) / 60:.1f} min. Checkpoint : {ckpt_path}")
    return ckpt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="remplace train.epochs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    train(cfg, args.out)


if __name__ == "__main__":
    main()
