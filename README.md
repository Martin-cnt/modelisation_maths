# Contenu du dépot

Ce dépôt contient deux parties séparées :
- `TP/` : mes solutions aux TP1, TP2 et TP3.
- `Projet/` : mon projet personnel (PageRank sur un réseau de passes de foot), lancé avec `projet.py`.



# Projet : PageRank sur un réseau de passes -> l'équipe de France de football

## La question

Le joueur le plus important d'une équipe est-il celui qui reçoit le plus de passes ?
On compare le classement PageRank au simple nombre de passes reçues, pour la France à la Coupe du monde 2022.

## Données

Passes réussies lors de 3 matchs de la France (quart contre l'Angleterre, demi contre le Maroc, finale contre l'Argentine),
issues des données ouvertes StatsBomb : https://github.com/statsbomb/open-data
Le fichier data/passes.csv est fourni (passes extraites des données StatsBomb).
L'analyse détaillée porte sur la finale, côté français.

## Lancer

```
pip install numpy matplotlib networkx
cd Projet
python projet.py
```

## Méthode

1. Matrice `A` : `A[i, j]` = nombre de passes réussies du joueur i au joueur j.
2. Matrice de transition `P` : on divise chaque ligne par sa somme (chaque ligne somme à 1).
3. PageRank écrit à la main (puissance itérée), comparé à `nx.pagerank`.
4. Comparaison avec le nombre de passes reçues, puis variation de l'amortissement, retrait d'un joueur et entropie des passes.

## Résultats

**Le code est correct** : l'écart avec networkx est de 3.8e-13.

**PageRank ressemble au nombre de passes reçues** (corrélation 0.98), mais pas en tête du classement :

![PageRank des joueurs français en finale](Projet/resultats/pagerank_finale.png)

![PageRank contre nombre de passes reçues](Projet/resultats/pagerank_contre_passes.png)

- Upamecano reçoit le plus de passes (55) mais n'est que 4e en PageRank. Koundé est 1er en PageRank avec 47 passes reçues.
- Les quatre premiers sont très proches (de 0.0991 à 0.1040) : avec un amortissement de 0.99, c'est Varane qui passe premier.
- Si on ignore le nombre de passes (liens 0/1), la corrélation avec les passes reçues tombe à 0.85.
- Amortissement 0.5, 0.85, 0.99 : 16, 24 puis 27 itérations. Plus l'amortissement est proche de 1, plus c'est lent.
- Retirer Koundé fait sortir Varane du trio de tête : les deux sont très liés dans le jeu.
- Entropie : 3.00 bits par passe pour l'équipe, contre 4.00 pour un choix au hasard.
- Sur les autres matchs, la corrélation reste entre 0.95 et 0.99.

## Limites

- Un seul match donne peu de passes (environ 450) : les remplaçants (Konaté, Fofana) ont un PageRank peu fiable.
- Retirer un joueur du graphe ne dit pas ce que l'équipe aurait vraiment fait sans lui.
- Seules les passes réussies sont comptées.
- Dans un réseau de passes presque tout le monde passe à presque tout le monde, donc PageRank diffère peu du comptage simple.

## Usage d'une IA

Un assistant IA m'a aidé pour le code et la structure du README. J'ai relu et modifié le code, vérifié les résultats et rempli le README moi-même.

