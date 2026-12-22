# Projet 4 · Comprendre et accélérer la diffusion

> On construit un petit modèle de diffusion (U-Net compact) sur Fashion-MNIST, puis on réduit le nombre
> d'étapes nécessaires pour générer une image : de **1000 pas (DDPM)** à **5–20 pas (DDIM, DPM-Solver++)**,
> en mesurant le compromis **vitesse / qualité / diversité**.

📘 **Nouveau dans le projet ?** Lire d'abord [`EXPLICATIONS.md`](EXPLICATIONS.md) : ce qu'on a fait, avec quels outils et pourquoi.
Le rapport est dans [`report/rapport.md`](report/rapport.md).

Tout tourne sur **Google Colab (GPU T4 gratuit)**. Le pic de mémoire GPU est de l'ordre de 1 à 2 Go, bien sous la limite de 12 Go.

---

## Démarrage rapide (Colab)

**Option A, la plus simple** : ouvrir `PROJET_COMPLET_colab.ipynb` dans Colab
(Fichier → Importer un notebook), choisir **Exécution → Modifier le type d'exécution → GPU T4**, puis
**Exécution → Tout exécuter**. Ce notebook contient tout le code et ne demande aucun autre fichier.

**Option B, le travail d'équipe avec GitHub** : utiliser les notebooks numérotés de `notebooks/`.
Dans la première cellule de chaque notebook, mettre l'adresse du dépôt :

```python
REPO_URL = "https://github.com/<votre-compte>/diffusion-fashion.git"
```

Les checkpoints et les résultats sont enregistrés sur **Google Drive** (`MyDrive/diffusion-fashion/`).
Si Colab se déconnecte, il suffit de relancer la cellule d'entraînement : elle **reprend** au dernier checkpoint.

### En ligne de commande (dans Colab)

```bash
python -m src.train --config configs/fmnist_5classes.yaml --out /content/drive/MyDrive/diffusion-fashion/runs/fmnist_5classes
python demo/app.py --ckpt /content/drive/MyDrive/diffusion-fashion/runs/fmnist_5classes/last.pt --share
```

---

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `EXPLICATIONS.md` | Explication complète du projet, des outils et des choix |
| `DEMO_colab.ipynb` | Lance seulement la démo, à partir du modèle sauvegardé sur Drive |
| `PROJET_COMPLET_colab.ipynb` | Notebook tout-en-un : code, entraînement, évaluation et démo |
| `notebooks/` | `01_donnees` · `02_baseline` · `03_modele_entrainement` · `04_evaluation` · `05_demo` |
| `src/model.py` | U-Net compact (≈ 1,6 M paramètres) conditionné par le temps et la classe |
| `src/diffusion.py` | Calendriers de bruit, perte, échantillonneurs DDPM / DDIM / DPM-Solver++, guidance |
| `src/train.py` | Entraînement (EMA, précision mixte, reprise, budget de temps) |
| `src/evaluate.py` | Classifieur de référence, FID-classifieur, précision/rappel, diversité, mémorisation |
| `src/plots.py` | Figures du rapport |
| `src/data.py` | Fashion-MNIST / CIFAR-10, sous-ensemble de classes |
| `configs/` | Paramètres des expériences (YAML) |
| `data/` | Script de téléchargement et fiche des données (aucune donnée lourde) |
| `results/` | Figures (`figures/`) et tableaux CSV (`tables/`) |
| `demo/` | Application Gradio et vidéo de démonstration |
| `report/` | Rapport final (6–8 pages) |
| `docs/` | Fiche du modèle, licences, réflexion éthique |

---

## Méthode

**Données** : Fashion-MNIST, 5 classes (T-shirt, Pantalon, Sandale, Sac, Bottine) et 4 000 images par classe, soit
**20 000 images** en 28 × 28 niveaux de gris. Ensuite, le jeu complet (60 000 images, 10 classes), puis CIFAR-10 en option.

**Modèle** : U-Net compact 28 → 14 → 7, avec des blocs résiduels, une attention à la résolution 7 × 7, un encodage
sinusoïdal du temps et un plongement de classe. Le réseau prédit le bruit ε ajouté à l'image.

**Entraînement** : T = 1000 pas, calendrier linéaire (et cosinus pour la comparaison), 30 époques, AdamW 2e-4,
EMA 0,999. L'étiquette est supprimée 10 % du temps pour permettre le *classifier-free guidance*.

**Façons de retirer le bruit comparées** :

| Échantillonneur | Principe | Pas |
|---|---|---|
| DDPM ancestral | inverse la chaîne de Markov pas à pas (stochastique) | 1000 |
| DDIM η = 0 | trajectoire déterministe, saute des pas | 5 – 250 |
| DDIM η = 1 | version stochastique de DDIM (≈ DDPM avec des pas sautés) | 10 – 250 |
| DPM-Solver++ 2M | solveur d'EDO d'ordre 2 multipas | 5 – 50 |

Variantes étudiées en plus : la **guidance** (w = 0 à 7), le **calendrier** (linéaire ou cosinus) et l'**espacement des pas**
(uniforme ou quadratique).

**Évaluation** : 1 000 images générées par configuration, comparées au **jeu de test** :

- **FID-classifieur** : distance de Fréchet dans l'espace d'un CNN entraîné sur Fashion-MNIST. Le FID Inception
  est peu adapté à des images 28 × 28 en gris ; ce score n'est donc pas comparable aux FID publiés.
- **Précision / rappel** (k-NN) : la qualité et la couverture de la distribution.
- **Exactitude de classe** : le respect de la classe demandée.
- **Diversité intra-classe** : relative aux vraies images, où 1,0 signifie aussi varié que le réel.
- **Temps par image**, nombre d'évaluations du réseau (NFE) et mémoire GPU.
- **Mémorisation** : distance au plus proche voisin dans le jeu d'entraînement.

Points de repère : réel contre réel (le meilleur score possible), une baseline gaussienne par classe (ACP) et du bruit pur.

---

## Résultats principaux

Mesures réelles sur Google Colab (GPU T4), 1 000 images générées par configuration, guidance w = 2 :

| Méthode | Étapes | ms / image | FID-clf ↓ | Exactitude classe ↑ | Accélération |
|---|---|---|---|---|---|
| DDPM | 1000 | 552,1 | 0,27 | 100 % | × 1 |
| DDIM η=0 | 50 | 27,9 | 0,25 | 100 % | × 20 |
| DDIM η=0 | 10 | 5,6 | 0,64 | 99,9 % | × 99 |
| DPM-Solver++ | 10 | 5,6 | 0,30 | 100 % | × 99 |
| DPM-Solver++ | 5 | 2,8 | 0,31 | 99,3 % | × 196 |
| Baseline gaussienne | – | – | 2,53 | 95,3 % | – |

**À retenir** : avec 10 étapes, DPM-Solver++ donne la même qualité que DDPM avec 1000 étapes, 99 fois plus vite.
L'entraînement prend 8,3 minutes, avec au plus 948 Mo de mémoire GPU. Le classifieur de référence reconnaît 99,1 % des images de test.

Restent à exécuter : la vérification de la copie des données, la comparaison des calendriers de bruit et la guidance au-delà de 2
(notebook 04, sections 4 et 5). Voir `report/Rapport_Projet4_Diffusion_EMSI.docx`, la présentation `report/Soutenance_Projet4_Diffusion.pptx` et `results/`.

---|---|---|---|---|---|
| DDPM | 1000 | … | … | … | × 1 |
| DDIM η=0 | 50 | … | … | … | … |
| DDIM η=0 | 10 | … | … | … | … |
| DPM-Solver++ | 10 | … | … | … | … |
| Baseline gaussienne | – | – | … | … | – |

Figures : `results/figures/04_pas_vs_qualite.png`, `04_pareto_vitesse_qualite.png`, `04_guidance.png`,
`04_grilles_echantillonneurs.png`.

---

## Répartition du travail (exemple pour 3 à 4 personnes)

Créer une **issue GitHub** par tâche et l'assigner. Chaque membre commite avec des messages précis.

| Membre | Responsabilités | Fichiers |
|---|---|---|
| A | Données, processus direct, calendriers de bruit | `src/data.py`, `notebooks/01`, `data/` |
| B | Modèle et entraînement (linéaire, cosinus, jeu complet) | `src/model.py`, `src/train.py`, `notebooks/03` |
| C | Échantillonneurs et accélération (DDIM, DPM-Solver, guidance) | `src/diffusion.py`, `notebooks/04` |
| D | Métriques, baselines, démo et vidéo | `src/evaluate.py`, `notebooks/02`, `demo/` |
| Tous | Rapport, fiche du modèle, éthique, soutenance | `report/`, `docs/` |

## Planning indicatif

| Semaine | Objectif | Livrable |
|---|---|---|
| 1 | Dépôt, données, processus direct | `01_donnees`, figures des calendriers |
| 2 | Classifieur de référence et baselines | `02_baseline`, tableau des baselines |
| 3 | Entraînement du U-Net (linéaire) | `03`, courbe de perte, premiers échantillons |
| 4 | DDIM et DPM-Solver, balayage du nombre de pas | figures vitesse/qualité |
| 5 | Guidance, calendrier cosinus, mémorisation | figures guidance et mémorisation |
| 6 | Extension (jeu complet ou CIFAR-10) et démo | `05_demo`, vidéo |
| 7 | Rapport et soutenance | `report/`, diapositives |

---

## Reproductibilité

- Graines fixées (`seed: 42`, sous-ensemble tiré avec la graine 0, évaluation avec des graines fixes).
- Toutes les configurations sont dans `configs/` ; la config utilisée est copiée dans le dossier du run (`config.json`).
- Les CSV de résultats sont écrits au fur et à mesure : relancer une évaluation saute les configurations déjà faites.

## Références

- Ho, Jain, Abbeel (2020). *Denoising Diffusion Probabilistic Models*.
- Song, Meng, Ermon (2021). *Denoising Diffusion Implicit Models*.
- Nichol, Dhariwal (2021). *Improved Denoising Diffusion Probabilistic Models* (calendrier cosinus).
- Ho, Salimans (2022). *Classifier-Free Diffusion Guidance*.
- Lu et al. (2022). *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*.
- Kynkäänniemi et al. (2019). *Improved Precision and Recall Metric for Assessing Generative Models*.
- Xiao, Rasul, Vollgraf (2017). *Fashion-MNIST*.
