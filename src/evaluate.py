"""Évaluation chiffrée des images générées.

Pourquoi un classifieur maison ? Le FID classique utilise Inception-v3 (images
couleur 299x299), peu adapté à des vêtements 28x28 en niveaux de gris. On
entraîne donc un petit CNN sur les données réelles et on utilise :

    - FID-classifieur : distance de Fréchet entre les caractéristiques (128-d)
      des images réelles et générées (plus bas = mieux). Pas comparable aux FID
      publiés, mais parfait pour comparer nos méthodes entre elles.
    - Précision / rappel (Kynkäänniemi et al. 2019) : qualité (les images
      générées tombent-elles dans la variété réelle ?) et couverture/diversité.
    - Exactitude de classe : le classifieur reconnaît-il la classe demandée ?
      Mesure l'effet de la guidance.
    - Diversité intra-classe : distance moyenne entre paires d'images d'une même
      classe dans l'espace des caractéristiques, rapportée à celle des vraies images.
    - Temps par image et mémoire GPU maximale.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader

from .utils import get_device, gpu_memory_mb, reset_gpu_memory, set_seed, timer


# ----------------------------------------------------------------------------
# Classifieur de référence
# ----------------------------------------------------------------------------
class RefClassifier(nn.Module):
    def __init__(self, in_ch=1, num_classes=10, img_size=28, feat_dim=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.feat = nn.Sequential(nn.Linear(128, feat_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat_dim, num_classes))

    def features(self, x):
        return self.feat(self.body(x))

    def forward(self, x):
        return self.head(self.features(x))


def train_classifier(train_ds, test_ds, num_classes, in_ch=1, img_size=28, epochs=8, out_path=None, device=None):
    """Entraîne le classifieur de référence (≈ 2 min sur T4) et renvoie (modèle, exactitude test)."""
    device = device or get_device()
    if out_path and os.path.exists(out_path):
        clf = RefClassifier(in_ch, num_classes, img_size).to(device)
        ck = torch.load(out_path, map_location=device)
        clf.load_state_dict(ck["state"])
        clf.eval()
        print(f"Classifieur chargé ({out_path}), exactitude test = {ck['acc']:.3f}")
        return clf, ck["acc"]

    set_seed(0)
    clf = RefClassifier(in_ch, num_classes, img_size).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3, weight_decay=1e-4)
    tl = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(tl))
    for ep in range(epochs):
        clf.train()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(clf(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = classifier_accuracy(clf, test_ds, device)
        print(f"  classifieur époque {ep + 1}/{epochs} : exactitude test {acc:.3f}")
    clf.eval()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        torch.save({"state": clf.state_dict(), "acc": acc}, out_path)
    return clf, acc


@torch.no_grad()
def classifier_accuracy(clf, ds, device):
    clf.eval()
    correct = n = 0
    for x, y in DataLoader(ds, batch_size=512):
        p = clf(x.to(device)).argmax(1).cpu()
        correct += (p == y).sum().item()
        n += len(y)
    return correct / n


@torch.no_grad()
def get_features(clf, x, batch=512):
    """x : tenseur (N,C,H,W) dans [-1,1]. Retourne (features (N,D), logits (N,K))."""
    clf.eval()
    dev = next(clf.parameters()).device
    feats, logits = [], []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(dev)
        f = clf.features(xb)
        feats.append(f.cpu())
        logits.append(clf.head(f).cpu())
    return torch.cat(feats), torch.cat(logits)


# ----------------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------------
def frechet_distance(f1: torch.Tensor, f2: torch.Tensor) -> float:
    f1, f2 = f1.double().numpy(), f2.double().numpy()
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)  # compatible anciennes et nouvelles versions de SciPy
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def precision_recall(real_f: torch.Tensor, fake_f: torch.Tensor, k: int = 3):
    """Précision/rappel par k plus proches voisins (Kynkäänniemi et al. 2019)."""
    def radii(f):
        d = torch.cdist(f, f)
        return d.kthvalue(k + 1, dim=1).values  # +1 : on ignore le point lui-même

    r_real, r_fake = radii(real_f), radii(fake_f)
    d_fr = torch.cdist(fake_f, real_f)  # (Nf, Nr)
    precision = (d_fr <= r_real[None, :]).any(1).float().mean().item()
    recall = (d_fr.T <= r_fake[None, :]).any(1).float().mean().item()
    return precision, recall


def intra_class_diversity(feats: torch.Tensor, labels: torch.Tensor) -> float:
    vals = []
    for c in labels.unique():
        f = feats[labels == c]
        if len(f) > 1:
            d = torch.pdist(f)
            vals.append(d.mean().item())
    return float(np.mean(vals))


def compute_metrics(clf, real_x, real_y, fake_x, fake_y, real_div=None):
    rf, _ = get_features(clf, real_x)
    ff, fl = get_features(clf, fake_x)
    fid = frechet_distance(rf, ff)
    prec, rec = precision_recall(rf, ff)
    acc = (fl.argmax(1) == fake_y).float().mean().item()
    div = intra_class_diversity(ff, fake_y)
    if real_div is None:
        real_div = intra_class_diversity(rf, real_y)
    return {
        "fid_clf": fid,
        "precision": prec,
        "recall": rec,
        "class_acc": acc,
        "diversity": div / real_div,  # 1.0 = aussi divers que les vraies images
    }


# ----------------------------------------------------------------------------
# Génération en lot + banc d'essai
# ----------------------------------------------------------------------------
def generate(model, diffusion, n_per_class, num_classes, shape, batch=500, seed=0, **kw):
    """Génère n_per_class images par classe. Retourne (x, y, secondes_par_image, mémoire_Mo)."""
    y_all = torch.arange(num_classes).repeat_interleave(n_per_class)
    xs = []
    reset_gpu_memory()
    total = 0.0
    for i in range(0, len(y_all), batch):
        yb = y_all[i:i + batch]
        with timer() as t:
            xb = diffusion.sample(model, len(yb), shape, y=yb, seed=seed + i, **kw)
        total += t()
        xs.append(xb.cpu())
    return torch.cat(xs), y_all, total / len(y_all), gpu_memory_mb()


def run_benchmark(model, diffusion, clf, real_x, real_y, configs, num_classes, shape,
                  n_per_class=200, out_csv=None, seed=0, batch=500):
    """configs : liste de dict, ex. {"method": "ddim", "steps": 20, "eta": 0.0, "guidance": 2.0}.
    Retourne un DataFrame avec toutes les métriques. Sauvegarde en CSV au fur et à mesure."""
    rf, _ = get_features(clf, real_x)
    real_div = intra_class_diversity(rf, real_y)
    rows = []
    done = set()
    if out_csv and os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {(r["method"], int(r["steps"]), float(r["eta"]), float(r["guidance"]), r.get("spacing", "uniform"))
                for r in rows}
    for c in configs:
        c = {"eta": 0.0, "guidance": 1.0, "steps": diffusion.T, "spacing": "uniform", **c}
        if c["method"] == "ddpm":
            c["steps"], c["eta"] = diffusion.T, 1.0
        key = (c["method"], int(c["steps"]), float(c["eta"]), float(c["guidance"]), c["spacing"])
        if key in done:
            continue
        fx, fy, spi, mem = generate(model, diffusion, n_per_class, num_classes, shape, seed=seed, batch=batch, **c)
        m = compute_metrics(clf, real_x, real_y, fx, fy, real_div)
        nfe = diffusion.T if c["method"] == "ddpm" else len(diffusion.timesteps(c["steps"], c["spacing"]))
        nfe *= 1 if c["guidance"] in (0.0, 1.0) else 2  # le CFG double les évaluations
        row = {**c, "nfe": nfe, "ms_per_image": spi * 1000, "gpu_mem_mb": mem, **m}
        rows.append(row)
        print(f"{c['method']:9s} {c['spacing'][:4]} steps={row['steps']:4d} eta={c['eta']:.1f} w={c['guidance']:.1f} | "
              f"FID={m['fid_clf']:.2f} P={m['precision']:.2f} R={m['recall']:.2f} "
              f"acc={m['class_acc']:.2f} div={m['diversity']:.2f} | {spi * 1000:.1f} ms/img")
        if out_csv:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Baseline et vérification de mémorisation
# ----------------------------------------------------------------------------
def gaussian_baseline(train_x, train_y, n_per_class, num_classes, n_components=50, seed=0):
    """Baseline simple : pour chaque classe, une gaussienne dans l'espace ACP des pixels."""
    g = torch.Generator().manual_seed(seed)
    out_x, out_y = [], []
    for c in range(num_classes):
        xc = train_x[train_y == c].flatten(1).double()
        mu = xc.mean(0)
        q = min(n_components, xc.shape[0] - 1, xc.shape[1])
        U, S, V = torch.pca_lowrank(xc - mu, q=q, center=False)
        coords = (xc - mu) @ V
        std = coords.std(0)
        z = torch.randn(n_per_class, q, generator=g, dtype=torch.float64) * std
        samples = (mu + z @ V.T).float().clamp(-1, 1)
        out_x.append(samples.view(n_per_class, *train_x.shape[1:]))
        out_y.append(torch.full((n_per_class,), c))
    return torch.cat(out_x), torch.cat(out_y)


@torch.no_grad()
def nearest_neighbours(fake_x, train_x, batch=256):
    """Plus proche voisin (distance L2 en pixels) de chaque image générée dans le jeu
    d'entraînement. Une distance quasi nulle signale une copie (mémorisation)."""
    tf = train_x.flatten(1)
    dists, idxs = [], []
    for i in range(0, len(fake_x), batch):
        d = torch.cdist(fake_x[i:i + batch].flatten(1), tf)
        v, j = d.min(1)
        dists.append(v)
        idxs.append(j)
    return torch.cat(dists), torch.cat(idxs)
