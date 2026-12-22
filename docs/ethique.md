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
Mesuré sur Colab : chaque entraînement a pris 8,3 minutes sur un GPU T4 (environ 70 W), soit environ 0,01 kWh. Le gain principal est à la génération : 10 étapes au lieu de 1000 font passer le temps par image de 552 ms à 5,6 ms, donc environ 100 fois moins de calcul.

## 6. Transparence
Les images de la démo sont présentées comme **synthétiques**. Le code, les configurations et les résultats sont
publics et reproductibles.
