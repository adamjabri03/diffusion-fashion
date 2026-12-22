# Fiche du modèle

| Élément | Description |
|---|---|
| Nom | Diffusion-FMNIST (U-Net compact) |
| Type | Modèle de diffusion débruiteur (DDPM, prédiction de ε), conditionné par la classe |
| Architecture | U-Net 28→14→7, 2 blocs résiduels par niveau, attention à 7×7, ≈ 1,6 M paramètres (base 32) |
| Entrée / sortie | Image bruitée 1×28×28, pas de temps t, classe → bruit prédit |
| Données d'entraînement | Fashion-MNIST, 5 classes, 20 000 images (voir `data/README.md`) |
| Entraînement | 30 époques, AdamW 2e-4, batch 128, EMA 0,999, AMP, T = 1000, calendrier linéaire ou cosinus |
| Matériel | Google Colab, GPU NVIDIA T4 (16 Go, dont moins de 12 Go utilisés) |
| Durée d'entraînement | 8,3 min pour 30 époques (17 s par époque), 948 Mo de mémoire GPU au maximum |
| Échantillonnage | DDPM (1000 pas), DDIM (η = 0 ou 1), DPM-Solver++ 2M ; guidance sans classifieur |

## Usage prévu
Projet pédagogique : comprendre la diffusion et étudier le compromis entre le nombre de pas, la qualité et la vitesse.

## Usages non prévus
- Toute utilisation commerciale ou en production.
- Toute présentation des images générées comme de vraies photographies de produits.

## Performances
Voir `results/tables/04_resume.csv` et le rapport. Les scores FID sont calculés avec un classifieur maison et
**ne sont pas comparables** aux FID publiés dans la littérature.

## Limites connues
- Résolution très faible (28×28), niveaux de gris, 5 ou 10 catégories seulement.
- Avec très peu de pas (≤ 5), les images deviennent floues ou incohérentes.
- Une guidance forte (w ≥ 5) réduit la diversité et peut produire des images saturées.
- Les biais du jeu Fashion-MNIST (style des articles Zalando, cadrage centré) sont reproduits.
