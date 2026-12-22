---
title: "Comprendre et accélérer la diffusion"
subtitle: "Projet 4 · IA générative visuelle"
author: "Adam El Jabri, Asmae Sadik et Lina Azougagh · Encadré par Pr. Mohammed El Hassouni"
date: "Décembre 2026"
lang: fr
---

# Résumé

Les modèles de diffusion produisent des images de grande qualité, mais leur génération est lente : la méthode d'origine (DDPM) appelle le réseau de neurones 1000 fois pour une seule image. Nous avons entraîné de zéro un modèle de diffusion compact, un U-Net de 1,62 million de paramètres, sur 20 000 images Fashion-MNIST réparties en 5 classes. L'entraînement a pris 8,3 minutes sur un GPU T4 de Google Colab, avec au plus 948 Mo de mémoire. Nous avons ensuite comparé quatre façons de retirer le bruit : DDPM, DDIM déterministe, DDIM stochastique et DPM-Solver++ 2M, de 1000 à 5 étapes. Avec **10 étapes, DPM-Solver++ génère une image en 5,6 ms contre 552 ms pour DDPM, soit 99 fois plus vite, pour une qualité équivalente** (FID-classifieur de 0,30 contre 0,27). DDIM atteint la qualité de DDPM vers 50 étapes, mais se dégrade nettement en dessous de 20. Une guidance w = 2 donne 100 % d'images de la bonne classe. La vérification de la copie des données, la comparaison des calendriers de bruit et les guidances supérieures à 2 sont prêtes dans le code, mais n'ont pas été exécutées.

# 1. Introduction

Depuis 2020, les modèles de diffusion sont devenus la méthode de référence pour générer des images. Ils sont plus stables à entraîner que les GAN et produisent des images plus variées. Leur principal défaut est le **coût de génération** : une image est obtenue en débruitant progressivement un bruit aléatoire, et chaque étape demande un passage complet dans le réseau.

Ce projet répond à une question simple : **combien d'étapes faut-il vraiment, et avec quelle méthode ?**

Nos contributions :

1. un modèle de diffusion compact, conditionné par la classe, entièrement reproductible sur Google Colab avec moins de 1 Go de mémoire GPU ;
2. une comparaison chiffrée de quatre échantillonneurs sur un même modèle, de 1000 à 5 étapes, selon la vitesse, la qualité et la diversité ;
3. une première étude de la *classifier-free guidance* ;
4. une démonstration interactive.

# 2. Notions

## 2.1 Processus direct

On part d'une image réelle x₀ et on lui ajoute du bruit gaussien sur T = 1000 étapes. On peut obtenir directement l'image bruitée à l'étape t :

> **xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε**, avec ε tiré d'une loi normale N(0, I)

où ᾱₜ est la part du signal qui reste : presque 1 au début, presque 0 à la fin.

## 2.2 Apprentissage

Un réseau εθ(xₜ, t, y) reçoit l'image bruitée, l'étape t et la classe y. Il apprend à prédire le bruit ajouté en minimisant l'erreur quadratique :

> **L = moyenne de ‖ ε − εθ(xₜ, t, y) ‖²**

## 2.3 Calendriers de bruit

Le calendrier fixe la quantité de bruit βₜ ajoutée à chaque étape. Le calendrier **linéaire** (Ho et al., 2020) fait croître βₜ de 10⁻⁴ à 0,02. Le calendrier **cosinus** (Nichol & Dhariwal, 2021) détruit l'information plus progressivement. Avec le calendrier linéaire, il reste moins de 1 % du signal **dès t = 673** ; avec le cosinus, seulement à partir de **t = 935**. Avec le calendrier linéaire, près d'un tiers des étapes travaille donc sur du bruit presque pur.

![Calendriers linéaire et cosinus : part du signal restant et bruit ajouté à chaque étape.](figures/01_calendriers.png){width=70%}

## 2.4 Quatre façons de retirer le bruit

- **DDPM** (Ho et al., 2020) inverse la chaîne étape par étape, en ajoutant un peu de hasard à chaque étape. Il fait les 1000 étapes.
- **DDIM** (Song et al., 2021) garde le même réseau entraîné, mais utilise un processus de génération non markovien. Avec η = 0, la trajectoire est déterministe, ce qui permet de **sauter des étapes**. Avec η = 1, le hasard est réinjecté.
- **DPM-Solver++ 2M** (Lu et al., 2022) voit la génération comme une équation différentielle et utilise un solveur d'ordre 2 qui réutilise la prédiction de l'étape précédente.

## 2.5 Classifier-free guidance

Pendant l'entraînement, la classe est remplacée par une classe « vide » dans 10 % des cas. Le même réseau sait donc prédire avec et sans classe. À la génération, on combine les deux :

> **ε̂ = εθ(xₜ, ∅) + w · [ εθ(xₜ, y) − εθ(xₜ, ∅) ]**

Avec w = 0, la génération ignore la classe ; avec w = 1, elle est conditionnelle simple ; au-delà, le respect de la classe est renforcé, au prix de deux appels au réseau par étape.

# 3. Données et protocole

## 3.1 Données

| Élément | Choix |
|---|---|
| Jeu | Fashion-MNIST (Zalando, licence MIT), 28 × 28, niveaux de gris |
| Classes | T-shirt, Pantalon, Sandale, Sac, Bottine |
| Entraînement | 4 000 images par classe, tirées avec une graine fixe : 20 000 images |
| Test | les 5 000 images de test de ces classes |
| Prétraitement | pixels normalisés dans [-1, 1], sans augmentation |

Ce choix suit la consigne du sujet : commencer avec 10 000 à 20 000 images et 3 à 5 classes. Le jeu de test n'est jamais vu par le modèle de diffusion.


## 3.2 Modèle et entraînement

| Élément | Valeur |
|---|---|
| Architecture | U-Net 28 → 14 → 7 → 14 → 28, 2 blocs résiduels par niveau, canaux 32 / 64 / 64 |
| Attention | à 7 × 7 et au milieu du réseau |
| Conditionnement | encodage sinusoïdal de t + plongement de la classe (5 classes + classe vide) |
| Paramètres | 1,62 million |
| Étapes de diffusion | T = 1000 |
| Entraînement | 30 époques, lot de 128, AdamW (2·10⁻⁴), EMA 0,999, précision mixte |
| Classe masquée | 10 % des exemples |
| Matériel | Google Colab, GPU NVIDIA T4 |

Deux modèles identiques sont entraînés : l'un avec le calendrier linéaire, l'autre avec le calendrier cosinus. Sauf mention contraire, les résultats concernent le modèle linéaire.

## 3.3 Métriques

Le FID standard repose sur Inception-v3, conçu pour des photos couleur de 299 × 299 pixels : il est peu adapté à nos images. Nous avons donc entraîné un **classifieur de référence** (un petit CNN) sur les vraies images. Il reconnaît **99,1 %** des images de test. Ses caractéristiques (128 dimensions) servent à calculer :

- le **FID-classifieur** (plus bas = mieux) ;
- la **précision** et le **rappel** (Kynkäänniemi et al., 2019), qui mesurent le réalisme et la couverture de la variété réelle ;
- l'**exactitude de classe**, c'est-à-dire la part des images reconnues comme la classe demandée ;
- la **diversité intra-classe**, rapportée à celle des vraies images (1,0 = aussi varié que le réel).

S'y ajoutent le temps par image, le nombre d'appels au réseau (NFE) et la mémoire GPU. Chaque configuration est évaluée sur **1 000 images générées** (200 par classe), comparées au jeu de test.

## 3.4 Points de repère

| Méthode | FID-clf ↓ | Précision ↑ | Rappel ↑ | Exactitude classe ↑ |
|---|---|---|---|---|
| Vraies images (entraînement) contre test | 0,09 | 0,93 | 0,91 | 100 % |
| Baseline gaussienne (ACP, 50 composantes) | 2,53 | 0,78 | 0,65 | 95,3 % |
| Bruit pur | 59,38 | 0,00 | 0,00 | 20,0 % |

La première ligne donne le meilleur score atteignable compte tenu de l'aléa d'échantillonnage. La baseline gaussienne, qui modélise chaque classe par une loi gaussienne, produit des silhouettes floues ; un modèle de diffusion utile doit nettement la battre.

# 4. Résultats

## 4.1 Entraînement

L'entraînement de 30 époques a duré **8,3 minutes** (17 s par époque), avec un pic de **948 Mo** de mémoire GPU, très en dessous de la limite de 12 Go. La perte passe d'environ 0,54 à la première époque à **0,039** à la trentième ; l'essentiel de la baisse a lieu pendant les cinq premières époques. Le modèle cosinus a pris le même temps ; sa perte finale (0,071) n'est pas comparable, car les deux calendriers ne présentent pas au réseau les mêmes niveaux de bruit.

![Courbe de perte du modèle linéaire.](figures/03_courbe_perte.png){width=45%}

![Images générées après 30 époques (DDIM, 50 étapes, w = 2), huit par classe.](figures/03_echantillons_fin_entrainement.png){width=42%}

Les images générées sont nettes et reconnaissables, avec une vraie variété dans chaque classe : sandales plates ou à talons, sacs à anses ou pochettes.

## 4.2 Nombre d'étapes et échantillonneurs

Tous les résultats ci-dessous utilisent une guidance w = 2. Le nombre d'appels au réseau est donc le double du nombre d'étapes.

| Méthode | Étapes | ms / image | Gain | FID-clf ↓ | Rappel |
|:-------------------|-------:|---------:|---------:|--------:|-------:|
| DDPM | 1000 | 552,1 | × 1 | 0,27 | 0,72 |
| DDIM η = 0 | 100 | 55,9 | × 10 | 0,23 | 0,74 |
| DDIM η = 0 | 50 | 27,9 | × 20 | 0,25 | 0,74 |
| DDIM η = 0 | 20 | 11,2 | × 49 | 0,37 | 0,68 |
| DDIM η = 0 | 10 | 5,6 | × 99 | 0,64 | 0,58 |
| DDIM η = 0 | 5 | 2,8 | × 198 | 1,88 | 0,30 |
| DDIM η = 1 | 20 | 11,2 | × 49 | 0,44 | 0,49 |
| DDIM η = 1 | 10 | 5,6 | × 99 | 0,69 | 0,45 |
| DPM-Solver++ | 20 | 11,2 | × 49 | 0,24 | 0,81 |
| DPM-Solver++ | 15 | 8,4 | × 66 | 0,17 | 0,83 |
| **DPM-Solver++** | **10** | **5,6** | **× 99** | **0,30** | **0,81** |
| DPM-Solver++ | 5 | 2,8 | × 196 | 0,31 | 0,77 |

L'exactitude de classe vaut 99 à 100 % pour toutes les configurations. La précision (0,70 à 0,90) et la diversité figurent avec le reste dans le tableau complet. Le tableau complet (avec aussi 250 étapes pour DDIM et 50 pour DPM-Solver++) se trouve dans `results/tables/04_pas_echantillonneurs.csv`.

![Compromis vitesse / qualité : chaque point est une configuration, étiquetée par son nombre d'étapes.](figures/04_pareto_vitesse_qualite.png){width=48%}

**Analyse.**

- **Le temps ne dépend que du nombre d'appels au réseau.** Pour un même nombre d'étapes, les trois méthodes rapides prennent exactement le même temps, par exemple 5,6 ms à 10 étapes. Ce qui les distingue, c'est la qualité obtenue pour ce budget.
- **DDIM déterministe** atteint la qualité de DDPM vers **50 étapes** (FID 0,25 contre 0,27), soit 20 fois plus vite. En dessous, il se dégrade : 0,37 à 20 étapes, 0,64 à 10, 1,88 à 5. À 5 étapes, son FID est proche de celui de la baseline gaussienne (2,53), et le rappel s'effondre à 0,30 : les images deviennent lisses et perdent leur variété.
- **DDIM stochastique** (η = 1) est un peu moins bon que la version déterministe à nombre d'étapes égal, et surtout moins varié (rappel 0,45 à 10 étapes contre 0,58). C'est ce que prédit la théorie : avec de grands sauts, le bruit réinjecté n'a pas le temps d'être corrigé.
- **DPM-Solver++** est le meilleur compromis. Il reste au niveau de DDPM jusqu'à 5 étapes (FID 0,31), alors que DDIM y est six fois moins bon. Son meilleur score est à 15 étapes (0,17), au-dessus duquel les écarts deviennent du même ordre que le bruit de mesure.

![Même bruit de départ, huit façons de générer. Chaque ligne d'une grille est une classe.](figures/04_grilles_echantillonneurs.png){width=74%}

La comparaison visuelle confirme les chiffres. DDIM donne presque les mêmes images de 100 à 10 étapes, car sa trajectoire est déterministe ; à 5 étapes, elles deviennent floues. DPM-Solver++ garde des détails nets à 5 étapes, avec seulement un peu de grain. DDIM stochastique produit d'autres images, puisque du bruit est réinjecté.


La trajectoire de la prédiction au fil des étapes (figure `04_trajectoire_ddim20.png` du dépôt) montre pourquoi on peut sauter des étapes : la silhouette et la classe sont fixées en quelques étapes, et les suivantes n'affinent que les détails.

## 4.3 Guidance

| Guidance w | ms / image | FID-clf ↓ | Précision | Rappel | Exactitude classe |
|---|---|---|---|---|---|
| 0 | 13,9 | 1,95 | 0,88 | 0,82 | 20 % |
| 1 | 14,0 | 0,60 | 0,88 | 0,86 | 96 % |
| 2 | 27,9 | 0,25 | 0,84 | 0,74 | 100 % |

*DDIM, 50 étapes. La ligne w = 2 provient du balayage de la section 4.2.*

Sans guidance (w = 0), le modèle ignore la classe : seules 20 % des images ont la classe demandée, ce qui correspond au hasard pour 5 classes. La précision reste pourtant élevée (0,88) : les images sont réalistes, mais d'une classe quelconque. Avec w = 1, l'exactitude monte à 96 % ; avec w = 2, elle atteint 100 % et le FID est le meilleur (0,25). En contrepartie, le rappel baisse de 0,86 à 0,74 : la guidance concentre les images sur les formes les plus typiques de chaque classe. Le temps double (14 → 28 ms), car il faut deux appels au réseau par étape.

La diversité intra-classe n'est pas comparable entre ces réglages. À w = 0 et w = 1, une partie des images n'est pas de la classe demandée, ce qui gonfle artificiellement la diversité mesurée (3,82 et 1,18). Les réglages w = 3 à 7 étaient prévus, mais l'exécution s'est arrêtée avant.

## 4.4 Démonstration

L'application Gradio (`demo/app.py`) permet de choisir une classe, un échantillonneur, un nombre d'étapes et la guidance. Elle affiche les images, marquées « synthétiques », ainsi que le temps de génération. Avec DPM-Solver++ à 10 étapes, une image est générée en 5,6 ms sur le T4.

# 5. Discussion et limites

- **Vérifications non exécutées.** Notre session Colab s'est arrêtée pendant le balayage de la guidance. Trois expériences sont codées dans le notebook 04, mais n'ont pas tourné : (1) la **vérification de la copie** des données d'entraînement, par la distance au plus proche voisin ; (2) la **comparaison des calendriers** linéaire et cosinus, dont le modèle cosinus est pourtant entraîné ; (3) les **guidances de 3 à 7**. Nous ne pouvons donc rien affirmer sur ces points.
- **Une seule exécution.** Nous n'avons pas d'intervalle de confiance. Des écarts de FID inférieurs à environ 0,1 (par exemple 0,17 contre 0,24) peuvent venir de l'aléa. Les conclusions principales reposent sur des écarts bien plus grands : 0,30 contre 1,88 à 5 étapes.
- **Métrique maison.** Le FID-classifieur convient pour classer nos méthodes, mais il dépend de notre classifieur et ne se compare pas aux FID publiés.
- **Faible résolution.** À 28 × 28, les différences entre méthodes sont probablement plus faibles qu'en haute résolution ; les conclusions devraient être vérifiées sur CIFAR-10.
- **Pistes.** La distillation progressive (Salimans & Ho, 2022) ou les modèles de cohérence permettraient de générer en 1 à 4 étapes.

# 6. Éthique

Le modèle génère des vêtements très basse résolution en niveaux de gris : le risque direct est négligeable. En revanche, les techniques d'accélération étudiées sont celles qui rendent les grands générateurs d'images rapides et peu coûteux, y compris pour des usages malveillants (désinformation, deepfakes). Fashion-MNIST reflète le catalogue d'un seul distributeur, et nos mesures montrent que la guidance réduit la couverture de la variété réelle (rappel de 0,86 à 0,74), donc accentue l'uniformisation. Le risque de copie des données d'entraînement reste à vérifier (section 5). Enfin, passer de 1000 à 10 étapes divise le calcul par image par environ 100, ce qui réduit d'autant l'énergie consommée.

# 7. Conclusion

Nous avons construit et entraîné de zéro un modèle de diffusion compact en 8 minutes sur un GPU gratuit, puis comparé quatre façons de retirer le bruit. Le résultat principal est net : **DPM-Solver++ avec 10 étapes génère des images de même qualité que DDPM avec 1000 étapes, 99 fois plus vite.** DDIM est une bonne solution jusqu'à environ 20 à 50 étapes, mais s'effondre à 5 étapes, là où DPM-Solver++ tient encore. Une guidance w = 2 assure 100 % d'images de la bonne classe, au prix d'un temps doublé et d'une diversité un peu réduite. Les prochaines étapes sont de terminer les vérifications restantes (copie des données, calendrier cosinus, guidance forte), de répéter les mesures avec plusieurs graines, puis de passer à CIFAR-10.

# Outils utilisés

Google Colab (GPU T4), Google Drive, GitHub, VS Code, Python 3, PyTorch, torchvision, NumPy, SciPy, pandas, Matplotlib, PyYAML et Gradio. Aucun modèle pré-entraîné : le U-Net et le classifieur de référence ont été entraînés de zéro.

# Références

1. Ho, J., Jain, A., Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS.
2. Song, J., Meng, C., Ermon, S. (2021). *Denoising Diffusion Implicit Models*. ICLR.
3. Nichol, A., Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML.
4. Ho, J., Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. NeurIPS Workshop.
5. Lu, C. et al. (2022). *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*.
6. Kynkäänniemi, T. et al. (2019). *Improved Precision and Recall Metric for Assessing Generative Models*. NeurIPS.
7. Salimans, T., Ho, J. (2022). *Progressive Distillation for Fast Sampling of Diffusion Models*. ICLR.
8. Xiao, H., Rasul, K., Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*.
