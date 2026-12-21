"""PageRank sur un réseau de passes : le joueur le plus important est-il
celui qui touche le plus de ballons ?

Données : passes réussies de trois matchs de la France, Coupe du monde 2022
(StatsBomb open data, voir telecharger_donnees.py).
"""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

os.makedirs("resultats", exist_ok=True)

# === Etape 1 : charger les passes et construire la matrice ===
print("\nEtape 1 :\n")

passes = []
with open("data/passes.csv", encoding="utf-8") as f:
    for ligne in csv.DictReader(f):
        passes.append(ligne)
print("passes chargées :", len(passes))

FINALE = "Finale : Argentine - France"


COURTS = {
    "Lionel Andrés Messi Cuccittini": "Messi",
    "Damián Emiliano Martínez": "E. Martínez",
    "Lisandro Martínez": "L. Martínez",
    "Lautaro Javier Martínez": "Lautaro",
    "Rodrigo Javier De Paul": "De Paul",
    "Alexis Mac Allister": "Mac Allister",
    "Ángel Fabián Di María Hernández": "Di María",
    "Cristian Gabriel Romero": "Romero",
    "Nahuel Molina Lucero": "Molina",
    "Kylian Mbappé Lottin": "Mbappé",
    "Theo Bernard François Hernández": "T. Hernández",
    "Enzo Fernandez": "Enzo",
    "Julián Álvarez": "Álvarez",
}


def raccourcir(nom):
    """Nom court pour les affichages : un dictionnaire pour les cas piégeux,
    sinon le dernier mot du nom."""
    return COURTS.get(nom, nom.split()[-1])


def construire(match, equipe):
    """Renvoie la liste des joueurs et la matrice A : A[i, j] = nombre de
    passes réussies du joueur i vers le joueur j."""
    liste = [p for p in passes if p["match"] == match and p["equipe"] == equipe]
    joueurs = sorted({p["passeur"] for p in liste} | {p["receveur"] for p in liste})
    num = {nom: i for i, nom in enumerate(joueurs)}
    A = np.zeros((len(joueurs), len(joueurs)))
    for p in liste:
        A[num[p["passeur"]], num[p["receveur"]]] += 1
    return joueurs, A


joueurs, A = construire(FINALE, "France")
n = len(joueurs)
print("joueurs :", n, "| passes :", int(A.sum()))
print("passes émises   :", A.sum(axis=1).astype(int))
print("passes reçues   :", A.sum(axis=0).astype(int))


# === Etape 2 : matrice de transition ===
print("\nEtape 2 :\n")


def transition(A):
    """Normalise chaque ligne. Un joueur qui n'a jamais passé le ballon
    (ligne nulle) est un puits : on le laisse à 0 ici, pagerank() s'en occupe."""
    sommes = A.sum(axis=1, keepdims=True)
    return np.divide(A, sommes, out=np.zeros_like(A), where=sommes > 0)


P = transition(A)
sommes_lignes = P.sum(axis=1)
print("lignes qui somment à 1 :", int((np.isclose(sommes_lignes, 1)).sum()), "sur", n)
print("lignes nulles (puits) :", [raccourcir(joueurs[i]) for i in range(n) if sommes_lignes[i] == 0])


# === Etape 3 : PageRank à la main, puis networkx ===
print("\nEtape 3 :\n")


def pagerank(P, amortissement=0.85, iterations=1000, tolerance=1e-12):
    """Puissance itérée. Un puits (ligne nulle) renvoie le ballon
    à un joueur tiré au hasard, comme le fait networkx."""
    n = P.shape[0]
    puits = P.sum(axis=1) == 0
    v = np.ones(n) / n
    for k in range(iterations):
        suivant = amortissement * (v @ P + v[puits].sum() / n) + (1 - amortissement) / n
        if np.abs(suivant - v).max() < tolerance:
            return suivant, k + 1
        v = suivant
    return v, iterations


def pagerank_networkx(joueurs, A, amortissement=0.85):
    G = nx.DiGraph()
    G.add_nodes_from(joueurs)
    for i in range(len(joueurs)):
        for j in range(len(joueurs)):
            if A[i, j] > 0:
                G.add_edge(joueurs[i], joueurs[j], weight=A[i, j])
    ref = nx.pagerank(G, alpha=amortissement, tol=1e-12, weight="weight")
    return np.array([ref[nom] for nom in joueurs])


rangs, iterations = pagerank(P)
ref = pagerank_networkx(joueurs, A)
print(f"convergence en {iterations} itérations, somme = {rangs.sum():.10f}")
print("écart maximal avec networkx :", np.abs(rangs - ref).max())


# === Etape 4 : la question. PageRank contre nombre de passes reçues ===
print("\nEtape 4 :\n")

recues = A.sum(axis=0)
rang_pagerank = np.argsort(-rangs)
rang_recues = np.argsort(-recues)

print(f"{'joueur':14s} {'PageRank':>9s} {'place PR':>9s} {'reçues':>7s} {'place reçues':>13s}")
for i in rang_pagerank:
    place_pr = int(np.where(rang_pagerank == i)[0][0]) + 1
    place_rc = int(np.where(rang_recues == i)[0][0]) + 1
    print(f"{raccourcir(joueurs[i]):14s} {rangs[i]:9.4f} {place_pr:9d} {int(recues[i]):7d} {place_rc:13d}")

# corrélation de rangs (Spearman, calculé à la main : corrélation des places)
places_pr = np.argsort(np.argsort(-rangs))
places_rc = np.argsort(np.argsort(-recues))
print("corrélation entre les deux classements :", np.corrcoef(places_pr, places_rc)[0, 1])

ordre = np.argsort(rangs)
plt.figure(figsize=(8, 6))
plt.barh([raccourcir(joueurs[i]) for i in ordre], rangs[ordre])
plt.xlabel("PageRank")
plt.title("Finale : PageRank du réseau de passes de la France")
plt.tight_layout()
plt.savefig("resultats/pagerank_finale.png", dpi=120)
plt.close()

plt.figure(figsize=(5, 5))
plt.scatter(recues, rangs)
for i in range(n):
    plt.annotate(raccourcir(joueurs[i]), (recues[i], rangs[i]), fontsize=7)
plt.xlabel("passes reçues")
plt.ylabel("PageRank")
plt.title("PageRank contre nombre de passes reçues")
plt.tight_layout()
plt.savefig("resultats/pagerank_contre_passes.png", dpi=120)
plt.close()


# Même question, mais en comptant les liens comme au TP2 (exercice 3.1) :
# on ignore le nombre de passes, on garde seulement "i a passé au moins une fois à j"
A_binaire = (A > 0).astype(float)
rangs_binaire, _ = pagerank(transition(A_binaire))
liens_entrants = A_binaire.sum(axis=0)
places_bin = np.argsort(np.argsort(-rangs_binaire))
print("\nGraphe sans poids (liens 0/1) :")
print("corrélation PageRank sans poids / passes reçues :", np.corrcoef(places_bin, places_rc)[0, 1])
print("corrélation PageRank sans poids / PageRank avec poids :", np.corrcoef(places_bin, places_pr)[0, 1])

# Qui est sur-évalué ou sous-évalué par PageRank par rapport à sa part de passes reçues ?
part_recues = recues / recues.sum()
ecart_relatif = rangs / part_recues - 1
print("\nPageRank / part des passes reçues - 1 (joueurs avec au moins 15 passes reçues) :")
for i in np.argsort(-ecart_relatif):
    if recues[i] >= 15:
        print(f"  {raccourcir(joueurs[i]):14s} {ecart_relatif[i]:+.1%}")


# === Etape 5 : influence de l'amortissement ===
print("\nEtape 5 :\n")

for d in [0.5, 0.85, 0.99]:
    r_d, it = pagerank(P, d)
    premier = joueurs[int(np.argmax(r_d))]
    print(f"d = {d} : {it} itérations, écart max-min = {r_d.max() - r_d.min():.4f}, premier : {raccourcir(premier)}")

# PageRank sans saut (d = 1) = distribution stationnaire de la marche
stationnaire, it_stat = pagerank(P, amortissement=1.0, iterations=20000)
print("d = 1 (stationnaire) :", it_stat, "itérations, premier :", raccourcir(joueurs[int(np.argmax(stationnaire))]))
print("écart entre PageRank (0.85) et stationnaire :", np.abs(rangs - stationnaire).max())


# === Etape 6 : retirer un joueur ===
print("\nEtape 6 :\n")


def sans_joueur(A, i):
    """Supprime la ligne et la colonne du joueur i."""
    gardes = [k for k in range(len(A)) if k != i]
    return A[np.ix_(gardes, gardes)], gardes


for i in rang_pagerank[:3]:
    A2, gardes = sans_joueur(A, i)
    r2, _ = pagerank(transition(A2))
    print("\nOn retire", raccourcir(joueurs[i]), ":")
    ancien = {joueurs[k]: rangs[k] for k in gardes}
    top_avant = sorted(ancien, key=lambda nom: -ancien[nom])[:3]
    top_apres = [joueurs[gardes[k]] for k in np.argsort(-r2)[:3]]
    print("  top 3 avant :", [raccourcir(x) for x in top_avant])
    print("  top 3 après :", [raccourcir(x) for x in top_apres])
    # qui gagne le plus, en relatif ?
    gains = {joueurs[gardes[k]]: r2[k] / ancien[joueurs[gardes[k]]] - 1 for k in range(len(gardes))}
    meilleur = max(gains, key=gains.get)
    print(f"  plus gros gain relatif : {raccourcir(meilleur)} ({gains[meilleur]:+.1%})")


# === Etape 7 : entropie, la prévisibilité de chaque joueur ===
print("\nEtape 7 :\n")


def entropie_lignes(P):
    """Entropie (en bits) de chaque ligne de P : à qui passe le joueur i ?"""
    H = np.zeros(len(P))
    for i in range(len(P)):
        for p in P[i]:
            if p > 0:
                H[i] -= p * np.log2(p)
    return H


H = entropie_lignes(P)
emises = A.sum(axis=1)
print(f"{'joueur':14s} {'passes':>7s} {'entropie':>9s} {'max possible':>13s}")
for i in np.argsort(-emises):
    if emises[i] >= 15:  # en dessous, l'entropie ne veut rien dire
        print(f"{raccourcir(joueurs[i]):14s} {int(emises[i]):7d} {H[i]:9.3f} {np.log2(n - 1):13.3f}")

# entropie conditionnelle de l'équipe, comme au TP2 : pondérée par la fréquence d'émission
poids = emises / emises.sum()
print("entropie de l'équipe :", (poids * H).sum(), "bits par passe | uniforme :", np.log2(n - 1))


# === Etape 8 : trois matchs, deux équipes ===
print("\nEtape 8 :\n")

matchs = sorted({p["match"] for p in passes})
for m in matchs:
    for equipe in sorted({q["equipe"] for q in passes if q["match"] == m}):
        j, A_m = construire(m, equipe)
        r_m, _ = pagerank(transition(A_m))
        rc = A_m.sum(axis=0)
        top3 = [raccourcir(j[k]) for k in np.argsort(-r_m)[:3]]
        premier_recues = raccourcir(j[int(np.argmax(rc))])
        correl = np.corrcoef(np.argsort(np.argsort(-r_m)), np.argsort(np.argsort(-rc)))[0, 1]
        print(f"{m.split(' :')[0]:16s} {equipe:9s} top3 PageRank {top3} | plus de passes reçues : {premier_recues} | corrélation {correl:.2f}")
