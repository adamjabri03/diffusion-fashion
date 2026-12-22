"""Chargement des données : Fashion-MNIST (principal) et CIFAR-10 (extension).

Les images sont normalisées dans [-1, 1]. Les classes choisies sont réindexées
0..K-1 pour le modèle ; `class_names` garde la correspondance.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

FMNIST_CLASSES = ["T-shirt/top", "Pantalon", "Pull", "Robe", "Manteau",
                  "Sandale", "Chemise", "Basket", "Sac", "Bottine"]
CIFAR_CLASSES = ["avion", "voiture", "oiseau", "chat", "cerf",
                 "chien", "grenouille", "cheval", "bateau", "camion"]


class Remap(torch.utils.data.Dataset):
    """Sous-ensemble + réindexation des étiquettes."""

    def __init__(self, base, indices, mapping):
        self.base, self.indices, self.mapping = base, list(indices), mapping

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.base[self.indices[i]]
        return x, self.mapping[int(y)]


def _targets(ds):
    t = ds.targets
    return t.numpy() if torch.is_tensor(t) else np.asarray(t)


def get_dataset(cfg: dict, train: bool = True, augment: bool = True):
    d = cfg["data"]
    root = d.get("root", "./data_cache")
    tf = [transforms.ToTensor(), transforms.Normalize([0.5] * d["channels"], [0.5] * d["channels"])]
    if d["name"] == "cifar10" and train and augment:
        tf.insert(0, transforms.RandomHorizontalFlip())
    tf = transforms.Compose(tf)

    if d["name"] == "fashion_mnist":
        base = datasets.FashionMNIST(root, train=train, download=True, transform=tf)
        all_names = FMNIST_CLASSES
    elif d["name"] == "cifar10":
        base = datasets.CIFAR10(root, train=train, download=True, transform=tf)
        all_names = CIFAR_CLASSES
    else:
        raise ValueError(d["name"])

    classes = d.get("classes") or list(range(10))
    mapping = {c: i for i, c in enumerate(classes)}
    targets = _targets(base)
    rng = np.random.default_rng(d.get("seed", 0))
    max_per_class = d.get("max_per_class") if train else d.get("max_per_class_test")
    idx = []
    for c in classes:
        ci = np.where(targets == c)[0]
        if max_per_class:
            ci = rng.choice(ci, size=min(max_per_class, len(ci)), replace=False)
        idx.extend(ci.tolist())
    idx.sort()
    ds = Remap(base, idx, mapping)
    ds.class_names = [all_names[c] for c in classes]
    return ds


def get_loader(cfg: dict, train: bool = True):
    ds = get_dataset(cfg, train=train)
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        drop_last=train,
        num_workers=cfg["train"].get("num_workers", 2),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg["train"].get("num_workers", 2) > 0,
    )


def get_class_names(cfg: dict):
    d = cfg["data"]
    names = FMNIST_CLASSES if d["name"] == "fashion_mnist" else CIFAR_CLASSES
    classes = d.get("classes") or list(range(10))
    return [names[c] for c in classes]


def stack_dataset(ds, max_n=None, seed=0):
    """Charge (une partie d') un dataset en mémoire : X (N,C,H,W), Y (N,)."""
    n = len(ds)
    idx = np.arange(n)
    if max_n and max_n < n:
        idx = np.random.default_rng(seed).choice(n, max_n, replace=False)
    xs, ys = zip(*(ds[int(i)] for i in idx))
    return torch.stack(xs), torch.tensor(ys)
