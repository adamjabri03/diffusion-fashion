"""Télécharge Fashion-MNIST (et CIFAR-10 en option) dans ./data_cache.

    python data/download.py            # Fashion-MNIST (~30 Mo)
    python data/download.py --cifar    # + CIFAR-10 (~170 Mo)

Les données ne sont jamais ajoutées à Git (voir .gitignore).
"""
import argparse

from torchvision import datasets

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="./data_cache")
ap.add_argument("--cifar", action="store_true")
args = ap.parse_args()

for train in (True, False):
    ds = datasets.FashionMNIST(args.root, train=train, download=True)
    print(f"Fashion-MNIST {'train' if train else 'test'} : {len(ds)} images")
if args.cifar:
    for train in (True, False):
        ds = datasets.CIFAR10(args.root, train=train, download=True)
        print(f"CIFAR-10 {'train' if train else 'test'} : {len(ds)} images")
