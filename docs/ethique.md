# Réflexion éthique

## 1. Risques propres à ce projet (faibles)
Le modèle génère des vêtements en 28×28, en niveaux de gris : il ne peut produire ni visages, ni personnes, ni contenu
trompeur réaliste. Le risque direct est donc très faible.

## 2. Ce que le projet apprend de plus large
Les techniques étudiées (DDIM, solveurs rapides, guidance) sont celles qui rendent les grands générateurs
texte-image **rapides et bon marché**. Accélérer la génération réduit le coût énergétique par image, mais aussi le
coût de production d'images trompeuses en masse (deepfakes, désinformation).

## 3. Mémorisation et données d'entraînement
Un modèle de diffusion peut recopier ses données d'entraînement, ce qui pose un problème de droit d'auteur et de vie
privée quand les données sont sensibles. Nous mesurons ce risque (notebook 04, section 5) en comparant chaque image
générée à son plus proche voisin dans le jeu d'entraînement.

## 4. Biais
Fashion-MNIST reflète le catalogue d'un seul distributeur européen (Zalando) : styles, cadrage et catégories ne sont
pas représentatifs de la mode mondiale. Le modèle reproduit ces biais. La guidance forte accentue le phénomène : elle
réduit la diversité et pousse vers un « prototype » de chaque classe (voir la figure guidance / diversité).

## 5. Coût environnemental
Estimation à compléter : durée totale GPU (somme de `epoch_seconds` + évaluations) × puissance du T4 (≈ 70 W).
Exemple : 2 h de T4 ≈ 0,14 kWh. Passer de 1000 à 20 pas divise le coût de génération par environ 50.

## 6. Transparence
Les images de la démo sont présentées comme **synthétiques**. Le code, les configurations et les résultats sont
publics et reproductibles.
