"""Fonctions utilitaires : graine, device, configuration, sauvegarde d'images."""
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch
import yaml
from torchvision.utils import make_grid, save_image


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path: str) -> dict:
    """Charge un fichier YAML. La clé `base:` permet d'hériter d'une autre config."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        base = load_config(base_path)
        cfg = deep_update(base, cfg)
    return cfg


def deep_update(base: dict, new: dict) -> dict:
    out = dict(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def to_01(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1]"""
    return ((x.clamp(-1, 1) + 1) / 2).clamp(0, 1)


def save_grid(x: torch.Tensor, path: str, nrow: int = 8, pad: int = 2):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(to_01(x.detach().cpu()), path, nrow=nrow, padding=pad, pad_value=1.0)


def grid_numpy(x: torch.Tensor, nrow: int = 8, pad: int = 2) -> np.ndarray:
    """Retourne une grille (H, W, 3) uint8 pour matplotlib ou Gradio."""
    g = make_grid(to_01(x.detach().cpu()), nrow=nrow, padding=pad, pad_value=1.0)
    return (g.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


@contextmanager
def timer():
    """with timer() as t: ...  puis t() donne la durée en secondes (synchronisée GPU)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = {"t": None}
    yield lambda: result["t"]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    result["t"] = time.perf_counter() - start


def gpu_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


def reset_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
