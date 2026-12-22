# Fiche des données

## Fashion-MNIST (jeu principal)

| Élément | Valeur |
|---|---|
| Source | Zalando Research — https://github.com/zalandoresearch/fashion-mnist |
| Licence | MIT |
| Contenu | 70 000 images de vêtements en niveaux de gris, 28 × 28, 10 classes |
| Découpage officiel | 60 000 entraînement / 10 000 test |
| Taille | ≈ 30 Mo |
| Téléchargement | automatique via `torchvision.datasets.FashionMNIST` ou `python data/download.py` |

**Classes** : 0 T-shirt/top · 1 Pantalon · 2 Pull · 3 Robe · 4 Manteau · 5 Sandale · 6 Chemise · 7 Basket · 8 Sac · 9 Bottine

### Sous-ensemble utilisé (config `fmnist_5classes.yaml`)

Conformément aux consignes (« commencer avec 10 000 à 20 000 images et 3 à 5 classes ») :

- 5 classes visuellement distinctes : T-shirt (0), Pantalon (1), Sandale (5), Sac (8), Bottine (9)
- 4 000 images tirées au hasard par classe (graine fixe 0) → **20 000 images d'entraînement**
- Test : toutes les images de test de ces 5 classes (5 000 images)
- Prétraitement : conversion en tenseur, normalisation dans [-1, 1]. Aucune augmentation.

Le jeu complet (10 classes, 60 000 images) est utilisé ensuite avec `fmnist_full.yaml`.

### Utilisation des découpages

- **Entraînement du modèle de diffusion** : jeu d'entraînement uniquement.
- **Classifieur de référence** (pour les métriques) : entraîné sur le jeu d'entraînement.
- **Évaluation** : les images générées sont comparées au **jeu de test**, jamais vu par le modèle de diffusion.

## CIFAR-10 (extension)

| Élément | Valeur |
|---|---|
| Source | Krizhevsky, 2009 — https://www.cs.toronto.edu/~kriz/cifar.html |
| Contenu | 60 000 images couleur 32 × 32, 10 classes (50 000 / 10 000) |
| Taille | ≈ 170 Mo |
| Prétraitement | normalisation [-1, 1], retournement horizontal aléatoire |

## Ce qui n'est pas dans Git

Le dossier `data_cache/` (données téléchargées) et tous les checkpoints `*.pt` sont exclus par `.gitignore`.
Les checkpoints sont enregistrés sur Google Drive.
