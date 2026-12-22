# Explications du projet — ce qu'on a fait, comment, et avec quoi

Ce document explique **tout le projet** simplement : l'idée, les outils, chaque fichier, chaque étape, et
comment le relancer. Il sert aussi à préparer la soutenance.

---

## 1. Le projet en une phrase

On construit un **petit modèle de diffusion** qui génère des images de vêtements (Fashion-MNIST), puis on
cherche à **générer plus vite** : passer de **1000 étapes** de débruitage à **5–20 étapes** sans trop perdre en
qualité, et on mesure ce compromis avec des chiffres.

C'est le **Projet 4 · Comprendre et accélérer la diffusion** du sujet.

---

## 2. C'est quoi un modèle de diffusion ? (expliqué simplement)

1. **On abîme une image** en ajoutant un peu de bruit, encore et encore, sur 1000 étapes, jusqu'à ce qu'il ne
   reste que de la « neige » (bruit gaussien). C'est le **processus direct** : il est fixé, on ne l'apprend pas.
2. **On entraîne un réseau de neurones** (un U-Net) à faire l'inverse : à chaque étape, on lui montre une image
   bruitée et il doit **deviner le bruit** qui a été ajouté.
3. **Pour générer une image**, on part d'un bruit pur et on enlève le bruit petit à petit avec le réseau. Au bout
   des étapes, une image nouvelle apparaît.

**Le problème** : avec la méthode d'origine (DDPM), il faut **1000 passages** du réseau pour une seule image : c'est lent.
**Notre travail** : tester des méthodes qui en font **beaucoup moins** (DDIM, DPM-Solver++) et voir ce qu'on perd.

**Bonus — la guidance** : on peut demander une classe précise (« Sac », « Bottine »…). La *classifier-free
guidance* permet de régler la force avec laquelle le modèle respecte cette classe. Plus fort = plus fidèle à la
classe, mais moins varié.

---

## 3. Avec quoi on a travaillé (outils)

| Outil | À quoi il sert dans le projet |
|---|---|
| **Google Colab** (GPU NVIDIA T4) | Exécuter l'entraînement et l'évaluation. Imposé par le sujet (≤ 12 Go de VRAM). |
| **Google Drive** | Garder les modèles entraînés (checkpoints) et les résultats entre deux sessions Colab. |
| **GitHub** | Dépôt du projet : code, notebooks, résultats, rapport ; issues pour répartir les tâches. |
| **VS Code** (optionnel) | Éditer le code de `src/` confortablement et faire les commits Git. |
| **Python 3** | Langage du projet. |
| **PyTorch** | Construire et entraîner le réseau de neurones (U-Net), calcul sur GPU. |
| **torchvision** | Télécharger Fashion-MNIST / CIFAR-10, transformer les images, faire des grilles d'images. |
| **NumPy / SciPy** | Calculs numériques ; SciPy sert à la racine carrée de matrice du FID. |
| **pandas** | Tableaux de résultats (fichiers CSV). |
| **Matplotlib** | Toutes les figures du rapport. |
| **PyYAML** | Lire les fichiers de configuration des expériences (`configs/*.yaml`). |
| **Gradio** | La démo interactive (page web avec boutons et curseurs). |
| **Jupyter / notebooks** | Les étapes du projet, numérotées de 01 à 05. |

Aucun modèle pré-entraîné n'est utilisé : **tout est entraîné de zéro** par nous.

---

## 4. Les données

- **Fashion-MNIST** (Zalando, licence MIT) : 70 000 images de vêtements, **28 × 28 pixels, niveaux de gris**,
  10 classes.
- Comme le demande le sujet (« commencer avec 10 000 à 20 000 images et 3 à 5 classes »), on prend
  **5 classes bien différentes** : T-shirt, Pantalon, Sandale, Sac, Bottine, avec **4 000 images par classe**,
  soit **20 000 images** d'entraînement.
- Le **jeu de test** (5 000 images de ces classes) n'est **jamais** utilisé pour entraîner le modèle de diffusion :
  il sert de référence pour juger les images générées.
- Les pixels sont ramenés entre **-1 et 1** (c'est l'échelle attendue par le modèle de diffusion).
- Extensions prévues : les 10 classes (60 000 images), puis **CIFAR-10** (couleur 32 × 32).

Les données ne sont **pas** mises dans Git (trop lourdes) : elles se téléchargent automatiquement.

---

## 5. Ce qu'on a fait, étape par étape

### Étape 0 — Mettre en place le projet
- Création du dépôt avec l'organisation demandée par le sujet (`src/`, `notebooks/`, `configs/`, `data/`,
  `results/`, `demo/`, `report/`, `docs/`).
- Choix de **Colab pour le calcul** et de **GitHub pour le code** : les notebooks Colab récupèrent le code du
  dépôt, et les modèles sont enregistrés sur Drive.

### Étape 1 — Comprendre le bruit (`notebooks/01_donnees.ipynb`)
- On affiche des exemples de chaque classe.
- On montre une image qui se dégrade de t = 0 à t = 999 (processus direct).
- On compare deux **calendriers de bruit** :
  - **linéaire** : l'image est presque détruite dès la moitié des étapes ;
  - **cosinus** : l'image est détruite plus progressivement.

### Étape 2 — Créer un outil de mesure et des points de repère (`notebooks/02_baseline.ipynb`)
- On entraîne un **petit classifieur** (CNN) sur les vraies images. Il sert d'« œil » pour noter les images
  générées.
- Trois repères :
  - **réel contre réel** : le meilleur score possible ;
  - **baseline gaussienne** : un générateur très simple (une loi gaussienne par classe), que la diffusion doit battre ;
  - **bruit pur** : le pire score.

### Étape 3 — Entraîner le modèle de diffusion (`notebooks/03_modele_entrainement.ipynb`)
- **U-Net compact** : environ **1,6 million de paramètres** (28×28 → 14×14 → 7×7 puis remontée), avec
  de l'attention à la plus petite résolution.
- Le réseau reçoit : l'image bruitée, le numéro de l'étape t, et la classe demandée.
- Réglages : 30 époques, lot de 128, AdamW (taux 2·10⁻⁴), **EMA** des poids (version lissée du modèle, de meilleure
  qualité), **précision mixte** (plus rapide sur GPU).
- **10 % du temps on cache la classe** : le modèle apprend aussi à générer sans classe, ce qui permet la guidance.
- On entraîne **deux modèles** : un avec le calendrier linéaire, un avec le calendrier cosinus.
- Sécurité Colab : sauvegarde régulière sur Drive et **reprise automatique** en cas de déconnexion.

### Étape 4 — Accélérer et mesurer (`notebooks/04_evaluation.ipynb`)
On compare **4 façons de retirer le bruit** avec le **même** modèle entraîné :

| Méthode | Idée | Nombre d'étapes testé |
|---|---|---|
| **DDPM** | méthode d'origine, aléatoire, toutes les étapes | 1000 |
| **DDIM η = 0** | trajectoire déterministe, on saute des étapes | 5 à 250 |
| **DDIM η = 1** | DDIM avec du hasard (proche de DDPM) | 10 à 250 |
| **DPM-Solver++ 2M** | solveur mathématique d'ordre 2, plus précis à chaque grand saut | 5 à 50 |

Puis :
- **guidance** w de 0 à 7 : respect de la classe contre diversité ;
- **calendrier** linéaire contre cosinus, et **espacement des étapes** uniforme contre quadratique ;
- **mémorisation** : pour chaque image générée, on cherche l'image d'entraînement la plus proche, pour vérifier que
  le modèle **ne recopie pas**.

Chaque configuration génère **1 000 images** (200 par classe) comparées au jeu de test.

### Étape 5 — Démo (`notebooks/05_demo.ipynb`, `demo/app.py`)
Une page web (Gradio) : on choisit une classe, une méthode, un nombre d'étapes et la guidance, puis on voit les
images générées et le **temps de génération**.

---

## 6. Comment on note les images (les métriques)

| Mesure | Ce qu'elle dit | Meilleur |
|---|---|---|
| **FID-classifieur** | À quel point l'ensemble des images générées ressemble à l'ensemble des vraies images | le plus bas |
| **Précision** | Proportion d'images générées « réalistes » (qui tombent là où sont les vraies) | haut |
| **Rappel** | Proportion de la variété réelle couverte par les images générées | haut |
| **Exactitude de classe** | Le classifieur reconnaît-il la classe demandée ? | haut |
| **Diversité** | Variété des images d'une même classe, comparée au réel (1,0 = aussi varié que le réel) | proche de 1 |
| **ms / image** | Vitesse de génération | bas |
| **NFE** | Nombre de passages dans le réseau (coût) | bas |
| **Distance au plus proche voisin** | Détecte les copies d'images d'entraînement | pas proche de 0 |

**Pourquoi un FID « maison » ?** Le FID classique utilise un réseau (Inception) fait pour des photos couleur de
299×299 pixels. Pour des vêtements de 28×28 en gris, il est peu adapté. On utilise donc les caractéristiques de
notre propre classifieur. **Conséquence** : nos chiffres servent à **comparer nos méthodes entre elles**, mais ne
sont pas comparables aux FID publiés dans les articles.

---

## 7. À quoi sert chaque fichier

| Fichier | Rôle |
|---|---|
| `PROJET_COMPLET_colab.ipynb` | Tout le projet dans un seul notebook (code + étapes 1 à 5) |
| `src/model.py` | Le U-Net |
| `src/diffusion.py` | Le bruit, la perte d'entraînement, les méthodes DDPM / DDIM / DPM-Solver++, la guidance |
| `src/train.py` | La boucle d'entraînement (EMA, sauvegarde, reprise) |
| `src/data.py` | Chargement de Fashion-MNIST / CIFAR-10 et choix des classes |
| `src/evaluate.py` | Classifieur de référence, métriques, baseline, test de mémorisation |
| `src/plots.py` | Les figures |
| `src/utils.py` | Petites fonctions (graine, chrono, grilles d'images) |
| `configs/*.yaml` | Les réglages de chaque expérience |
| `notebooks/01…05` | Les étapes du projet |
| `demo/app.py` | La démo Gradio |
| `data/README.md` | La fiche des données |
| `docs/` | Fiche du modèle, licences, réflexion éthique |
| `report/rapport.md` | Le rapport |
| `results/` | Figures et tableaux produits par les notebooks |

---

## 8. Comment relancer le projet

1. Ouvrir `PROJET_COMPLET_colab.ipynb` dans Google Colab.
2. Exécution → Modifier le type d'exécution → **GPU T4**.
3. Exécution → **Tout exécuter** et accepter l'accès à Google Drive.
4. Durée : environ 1 h à 1 h 30. Les résultats arrivent dans `MyDrive/diffusion-fashion/results/`.
5. Les résultats obtenus sur Colab sont déjà dans `results/` et dans le rapport (`report/`).

---

## 9. Questions probables à la soutenance (et réponses courtes)

- **Pourquoi DDIM peut-il sauter des étapes avec le même modèle ?** Parce que DDIM utilise le même entraînement
  que DDPM, mais un processus de génération différent, déterministe, qui ne dépend pas de chaque petite étape.
- **Pourquoi DPM-Solver++ est-il meilleur avec peu d'étapes ?** Il voit la génération comme une équation
  différentielle et utilise une méthode d'ordre 2 : chaque grand saut est plus précis.
- **Que fait la guidance ?** Elle combine la prédiction « avec classe » et « sans classe » pour pousser l'image vers
  la classe demandée. Trop forte, elle réduit la diversité.
- **Pourquoi la guidance coûte-t-elle deux fois plus ?** On fait deux passages du réseau par étape (avec et sans classe).
- **Le modèle recopie-t-il les données ?** On le vérifie avec la distance au plus proche voisin (section 5 du notebook 04).
- **Pourquoi Fashion-MNIST et pas des grandes images ?** Le sujet demande de commencer petit, et cela permet de
  faire beaucoup d'expériences dans le budget Colab.
- **Pourquoi l'EMA ?** La moyenne lissée des poids donne des images plus propres que les poids bruts.

---

## 10. Glossaire

- **Bruit gaussien** : valeurs aléatoires distribuées selon une loi normale.
- **U-Net** : réseau qui réduit l'image puis la reconstruit, avec des « raccourcis » entre les deux moitiés.
- **Époque** : un passage complet sur toutes les images d'entraînement.
- **Checkpoint** : sauvegarde du modèle.
- **EMA** : moyenne mobile exponentielle des poids du modèle.
- **Calendrier de bruit** : la quantité de bruit ajoutée à chaque étape.
- **NFE** : nombre d'évaluations du réseau (le vrai coût de la génération).
- **Guidance (CFG)** : réglage qui renforce le respect de la classe demandée.
