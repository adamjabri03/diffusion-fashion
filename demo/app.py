"""Démo interactive (Gradio) : choisir une classe, un échantillonneur et un nombre de pas,
puis afficher les images générées et le temps de génération.

Sur Colab :
    !python demo/app.py --ckpt /content/drive/MyDrive/diffusion/run1/last.pt --share
"""
import argparse
import os
import sys

import gradio as gr
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import get_class_names  # noqa: E402
from src.train import load_model_for_inference  # noqa: E402
from src.utils import grid_numpy, timer  # noqa: E402

SAMPLERS = {
    "DDIM (déterministe, η=0)": ("ddim", 0.0),
    "DDIM stochastique (η=1)": ("ddim", 1.0),
    "DPM-Solver++ 2M": ("dpmsolver", 0.0),
    "DDPM complet (1000 pas, lent)": ("ddpm", 1.0),
}


def build_demo(ckpt_path):
    model, diffusion, cfg = load_model_for_inference(ckpt_path)
    names = get_class_names(cfg)
    shape = (cfg["data"]["channels"], cfg["data"]["img_size"], cfg["data"]["img_size"])

    def generate(class_name, sampler, steps, guidance, n_images, seed):
        method, eta = SAMPLERS[sampler]
        y = torch.full((int(n_images),), names.index(class_name), dtype=torch.long)
        with timer() as t:
            x = diffusion.sample(model, int(n_images), shape, y=y, method=method, steps=int(steps),
                                 eta=eta, guidance=float(guidance), seed=int(seed))
        dt = t()
        n_eval = diffusion.T if method == "ddpm" else len(diffusion.timesteps(int(steps)))
        img = grid_numpy(x, nrow=4)
        img = torch.from_numpy(img).permute(2, 0, 1)[None].float()
        img = torch.nn.functional.interpolate(img, scale_factor=4, mode="nearest")[0].permute(1, 2, 0).byte().numpy()
        info = (f"**{dt:.2f} s** pour {int(n_images)} images "
                f"({dt / int(n_images) * 1000:.1f} ms/image) · {n_eval} passages du réseau"
                f"{' × 2 (guidance)' if guidance not in (0, 1) else ''}")
        return img, info

    with gr.Blocks(title="Diffusion Fashion-MNIST") as demo:
        gr.Markdown("# Comprendre et accélérer la diffusion\n"
                    "Choisissez une classe et un nombre de pas : moins de pas = plus rapide, "
                    "mais la qualité peut baisser. Toutes les images sont **synthétiques**.")
        with gr.Row():
            with gr.Column(scale=1):
                c = gr.Dropdown(names, value=names[0], label="Classe")
                s = gr.Dropdown(list(SAMPLERS), value=list(SAMPLERS)[0], label="Échantillonneur")
                st = gr.Slider(1, 200, value=20, step=1, label="Nombre de pas (ignoré pour DDPM)")
                w = gr.Slider(0, 7, value=2, step=0.5, label="Guidance w (0 = sans classe, 1 = conditionnel)")
                n = gr.Slider(4, 16, value=8, step=4, label="Nombre d'images")
                sd = gr.Number(value=0, precision=0, label="Graine")
                btn = gr.Button("Générer", variant="primary")
            with gr.Column(scale=2):
                out = gr.Image(label="Images générées", type="numpy")
                info = gr.Markdown()
        btn.click(generate, [c, s, st, w, n, sd], [out, info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build_demo(args.ckpt).launch(share=args.share)
