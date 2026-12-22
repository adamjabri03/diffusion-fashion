"""Figures pour le rapport (sauvegardées dans results/figures/)."""
import os

import matplotlib.pyplot as plt
import pandas as pd
import torch

from .utils import grid_numpy

METHOD_LABELS = {
    ("ddpm", 1.0): "DDPM (ancestral)",
    ("ddim", 0.0): "DDIM η=0",
    ("ddim", 1.0): "DDIM η=1",
    ("dpmsolver", 0.0): "DPM-Solver++ 2M",
}
COLORS = {"DDPM (ancestral)": "#888888", "DDIM η=0": "#2563eb", "DDIM η=1": "#f59e0b", "DPM-Solver++ 2M": "#16a34a"}


def _label(row):
    eta = {"ddpm": 1.0, "dpmsolver": 0.0}.get(row["method"], row["eta"])
    return METHOD_LABELS.get((row["method"], float(eta)), f"{row['method']} η={eta}")


def _save(fig, path):
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_schedules(diffusions: dict, path=None):
    """diffusions : {"linéaire": GaussianDiffusion, "cosinus": ...}"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for name, d in diffusions.items():
        ax[0].plot(d.abar.cpu(), label=name)
        ax[1].plot(d.betas.cpu(), label=name)
    ax[0].set(title="ᾱ_t : part du signal restant", xlabel="t")
    ax[1].set(title="β_t : bruit ajouté à chaque pas", xlabel="t", yscale="log")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def plot_forward_process(diffusion, x0, ts=(0, 50, 100, 200, 400, 600, 800, 999), path=None):
    """Montre une image se dégrader progressivement (processus direct)."""
    x0 = x0[:4]
    rows = []
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(x0.shape, generator=g).to(x0.device)
    for t in ts:
        tt = torch.full((len(x0),), t, dtype=torch.long, device=diffusion.device)
        rows.append(diffusion.q_sample(x0.to(diffusion.device), tt, noise.to(diffusion.device)).cpu())
    grid = torch.stack(rows, 1).flatten(0, 1)  # (4*len(ts), C, H, W)
    fig, ax = plt.subplots(figsize=(len(ts) * 1.1, 4.8))
    ax.imshow(grid_numpy(grid, nrow=len(ts)))
    ax.set_xticks([(i + 0.5) * (x0.shape[-1] + 2) for i in range(len(ts))])
    ax.set_xticklabels([f"t={t}" for t in ts])
    ax.set_yticks([])
    ax.set_title("Processus direct : on ajoute du bruit jusqu'à obtenir une gaussienne")
    return _save(fig, path)


def plot_trajectory(trajectory, path=None, title="Prédiction de x₀ au fil des pas"):
    """trajectory : liste de tenseurs (N,C,H,W) ; on montre la première image de chaque étape."""
    n = min(4, trajectory[0].shape[0])
    k = len(trajectory)
    sel = [trajectory[int(i)] for i in torch.linspace(0, k - 1, min(k, 10)).round().long()]
    grid = torch.stack([s[:n] for s in sel], 1).flatten(0, 1)
    fig, ax = plt.subplots(figsize=(len(sel) * 1.1, n * 1.2))
    ax.imshow(grid_numpy(grid, nrow=len(sel)))
    ax.axis("off")
    ax.set_title(title)
    return _save(fig, path)


def plot_loss(history_csv, path=None):
    h = pd.read_csv(history_csv)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(h["epoch"] + 1, h["loss"], marker="o", ms=3)
    ax.set(xlabel="époque", ylabel="perte MSE (bruit)", title="Courbe d'apprentissage")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_steps_tradeoff(df: pd.DataFrame, path=None, guidance=None):
    """FID, temps et exactitude en fonction du nombre de pas, pour chaque échantillonneur."""
    d = df.copy()
    if "spacing" in d:
        d = d[d["spacing"] == "uniform"]
    if guidance is not None:
        d = d[d["guidance"] == guidance]
    d["label"] = d.apply(_label, axis=1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for lab, g in d.groupby("label"):
        g = g.sort_values("steps")
        style = dict(marker="o", label=lab, color=COLORS.get(lab))
        if len(g) == 1:  # DDPM : un seul point
            style.update(marker="*", ms=14, linestyle="none")
        ax[0].plot(g["steps"], g["fid_clf"], **style)
        ax[1].plot(g["steps"], g["ms_per_image"], **style)
        ax[2].plot(g["steps"], g["class_acc"], **style)
    ax[0].set(xscale="log", xlabel="nombre de pas", ylabel="FID-classifieur (↓)", title="Qualité")
    ax[1].set(xscale="log", yscale="log", xlabel="nombre de pas", ylabel="ms / image", title="Vitesse")
    ax[2].set(xscale="log", xlabel="nombre de pas", ylabel="exactitude de classe (↑)", title="Respect de la classe")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    ax[0].legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_speed_quality(df: pd.DataFrame, path=None):
    """Front de Pareto : temps par image vs FID."""
    d = df.copy()
    if "spacing" in d:
        d = d[d["spacing"] == "uniform"]
    d["label"] = d.apply(_label, axis=1)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for lab, g in d.groupby("label"):
        ax.scatter(g["ms_per_image"], g["fid_clf"], label=lab, color=COLORS.get(lab), s=40)
        for _, r in g.iterrows():
            ax.annotate(str(int(r["steps"])), (r["ms_per_image"], r["fid_clf"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set(xscale="log", xlabel="ms par image (↓)", ylabel="FID-classifieur (↓)",
           title="Compromis vitesse / qualité (étiquette = nb de pas)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return _save(fig, path)


def plot_guidance(df: pd.DataFrame, path=None):
    """Effet de la guidance w sur qualité, respect de la classe et diversité."""
    d = df.sort_values("guidance")
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(d["guidance"], d["fid_clf"], "o-", color="#dc2626", label="FID-classifieur (↓)")
    ax1.set(xlabel="échelle de guidance w", ylabel="FID-classifieur")
    ax2 = ax1.twinx()
    ax2.plot(d["guidance"], d["class_acc"], "s-", color="#2563eb", label="exactitude de classe")
    ax2.plot(d["guidance"], d["diversity"], "^-", color="#16a34a", label="diversité relative")
    ax2.plot(d["guidance"], d["recall"], "d--", color="#9333ea", label="rappel")
    ax2.set(ylabel="score (0–1)", ylim=(0, 1.1))
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    ax1.grid(alpha=0.3)
    ax1.set_title("Guidance : respect de la classe contre diversité")
    return _save(fig, path)


def plot_sample_grid(grids: dict, path=None, ncol=None, nrow_img=None):
    """grids : {"titre": tenseur (N,C,H,W)} → sous-figures. nrow_img = images par ligne dans chaque grille."""
    n = len(grids)
    ncol = ncol or n
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.4 * nrow))
    axes = [axes] if n == 1 else list(getattr(axes, "flat", axes))
    for a, (title, x) in zip(axes, grids.items()):
        a.imshow(grid_numpy(x, nrow=nrow_img or int(len(x) ** 0.5 + 0.999)))
        a.set_title(title, fontsize=9)
        a.axis("off")
    for a in axes[n:]:
        a.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_nearest_neighbours(fake_x, train_x, idx, dists, n=8, path=None):
    """Ligne du haut : images générées ; ligne du bas : leur plus proche voisin réel."""
    sel = torch.arange(min(n, len(fake_x)))
    pairs = torch.cat([fake_x[sel], train_x[idx[sel]]])
    fig, ax = plt.subplots(figsize=(n * 1.1, 2.8))
    ax.imshow(grid_numpy(pairs, nrow=n))
    ax.axis("off")
    ax.set_title("Haut : générées  ·  Bas : plus proche image d'entraînement\n"
                 f"distance L2 médiane = {dists.median():.2f}", fontsize=9)
    return _save(fig, path)
