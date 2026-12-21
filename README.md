# PageRank sur un réseau de passes : le joueur le plus important est-il celui qui touche le plus de ballons ?

## La question

Dans un match de foot, on dit souvent qu'un joueur est « central » parce qu'il touche beaucoup de ballons.
Ce projet teste l'idée avec PageRank : un joueur est important si des joueurs importants lui passent le ballon
(c'est l'exercice 3.1 du TP2, « compter les liens ne suffit pas »). Est-ce que le classement PageRank
diffère vraiment du simple nombre de passes reçues ? Le cas étudié est l'équipe de France.

## Données

Passes réussies de trois matchs de la France à la Coupe du monde 2022
(quart de finale contre l'Angleterre, demi-finale contre le Maroc, finale contre l'Argentine),
issues des données ouvertes de StatsBomb (https://github.com/statsbomb/open-data).
`telecharger_donnees.py` les télécharge ; `data/passes.csv` est déjà fourni (2632 passes pour les deux équipes de chaque match).
Données StatsBomb, utilisées selon leur licence open data. L'analyse détaillée porte sur la finale (côté français).

## Lancer

```
pip install numpy matplotlib networkx
python projet.py
```

Le script affiche les résultats par étapes et enregistre deux graphiques dans `resultats/`.

## Méthode (notions du module utilisées)

1. **Matrice de transition** : `A[i, j]` = nombre de passes réussies de i vers j, puis chaque ligne est divisée
   par sa somme pour obtenir `P` (une ligne = la loi de probabilité de la prochaine destination du ballon).
   Vérification : les 17 lignes somment à 1.
2. **PageRank à la main** par puissance itérée (reprise du TP2), avec une gestion des joueurs sans passe sortante,
   comparé à `nx.pagerank` sur le graphe pondéré.
3. **Comparaison** du classement PageRank et du classement par passes reçues.
4. **Sensibilité** : amortissement (0.5, 0.85, 0.99), distribution stationnaire (sans saut), retrait d'un joueur.
5. **Entropie** de chaque ligne de `P` (en bits) : à quel point un joueur est prévisible dans ses passes (TP2, étape 5).

## Résultats (finale Argentine - France, côté français)

- **Réimplémentation correcte** : écart maximal avec networkx de 3.8e-13, soit la précision des flottants.
- **Les deux classements se ressemblent (corrélation 0.98), mais pas en tête.** Upamecano reçoit le plus de passes (55)
  et n'est que 4e en PageRank ; Koundé est 1er en PageRank avec 47 passes reçues (3e en passes). Les quatre
  premiers sont très proches (0.1040, 0.1021, 0.0998, 0.0991), donc la première place est fragile.
- **En rapportant PageRank à la part de passes reçues** (joueurs avec au moins 15 passes reçues), Upamecano est
  le plus défavorisé (-21.8 %) puis Varane (-13.2 %) ; Griezmann (+11.9 %) et Thuram (+8.0 %) sont favorisés.
  Interprétation possible, à nuancer : Upamecano reçoit beaucoup de passes de joueurs peu centraux.
  (Muani, +24.8 %, n'a que 20 passes reçues : trop peu pour conclure.)
- **Le poids des passes compte.** Si l'on ignore le nombre de passes (graphe avec des liens 0/1, comme au TP2),
  la corrélation avec le nombre de passes reçues tombe à 0.85.
- **Amortissement** : 16, 24 puis 27 itérations pour d = 0.5, 0.85, 0.99, et un écart entre le plus fort et le plus faible
  rang de 0.0584, 0.0935 puis 0.1089. Même tendance qu'au TP2 : plus d est proche de 1, plus le classement est contrasté
  et plus la convergence est lente. **Le premier change** : Koundé à d = 0.5 et 0.85, Varane à d = 0.99 et sans saut (d = 1,
  28 itérations). Le saut aléatoire peut donc modifier le leader quand les scores sont serrés.
- **Retrait d'un joueur** : retirer Koundé fait sortir Varane du trio de tête (Upamecano, Rabiot, Tchouaméni lui succèdent)
  et Camavinga gagne +30.9 % ; retirer Varane place Rabiot en tête ; retirer Tchouaméni ne change pas le trio de tête
  (Thuram +27.0 %). Koundé et Varane semblent donc très liés dans la circulation du ballon.
- **Entropie** : l'équipe a 3.00 bits par passe, contre 4.00 pour un choix uniforme entre 16 coéquipiers.
  Parmi les joueurs avec au moins 15 passes, Tchouaméni (3.34) et Rabiot (3.30) sont les moins prévisibles,
  Camavinga (2.79) le plus prévisible.
- **Autres matchs** : la corrélation reste entre 0.95 et 0.99 pour les six équipes testées. Contre l'Angleterre,
  Dembélé est premier à la fois en PageRank et en passes reçues.

## Limites

- Un match = quelques centaines de passes sur ~17 joueurs. Les joueurs entrés en cours de match (Konaté, Fofana)
  ont très peu de passes et leur PageRank n'est pas fiable ; les +30 % après retrait d'un joueur concernent parfois
  des joueurs à faible score.
- Je retire un joueur du graphe sans recalculer ce que l'équipe aurait réellement fait sans lui :
  les joueurs restants ne changeraient pas leur façon de passer comme le suppose le modèle.
- Seules les passes réussies sont comptées, ce qui exclut les passes perdues. Le réseau mesure la circulation
  du ballon, pas la qualité du jeu.
- Un réseau de passes est dense (presque tout le monde passe à presque tout le monde), donc la « qualité » des liens varie
  peu d'un joueur à l'autre, contrairement au petit site du TP2. C'est pourquoi PageRank ressemble beaucoup au comptage.
- Je n'ai pas utilisé la SVD ni la dérivation automatique.

## Usage d'une IA

[À COMPLÉTER PAR TOI : par exemple « Un assistant m'a aidé à écrire le squelette du code et à structurer ce README. »
Puis ce que tu as vérifié toi-même : que les lignes de P somment à 1, que l'écart avec networkx est bien de l'ordre de 1e-13,
que les chiffres du README correspondent à ce que ton exécution affiche.]
