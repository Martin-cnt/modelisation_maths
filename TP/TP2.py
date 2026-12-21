import matplotlib.pyplot as plt
import numpy as np

# === Etape 1 ===
print("\nEtape 1 :\n")

PAGES = ["accueil", "cours", "tp", "exos", "biblio", "contact", "plan"]
LIENS = [
    ("accueil", "cours"), ("accueil", "tp"), ("accueil", "plan"),
    ("cours", "tp"), ("cours", "exos"),
    ("tp", "exos"), ("tp", "accueil"),
    ("exos", "tp"),
    ("biblio", "cours"), ("biblio", "accueil"),
    ("contact", "accueil"),
    ("plan", "accueil"), ("plan", "cours"), ("plan", "tp"),
    ("plan", "biblio"), ("plan", "contact"),
]

index = {nom: i for i, nom in enumerate(PAGES)}
A = np.zeros((len(PAGES), len(PAGES)))
for depart, arrivee in LIENS:
    A[index[depart], index[arrivee]] = 1

print("liens sortants :", A.sum(axis=1).astype(int))
print("liens entrants :", A.sum(axis=0).astype(int))

P = A / A.sum(axis=1, keepdims=True)
print("chaque ligne somme à 1 :", np.allclose(P.sum(axis=1), 1))
print("depuis accueil :", P[index["accueil"]].round(3))

# exo 1.1
print("sommes par colonne :", P.sum(axis=0))


# === Etape 2 ===
print("\nEtape 2 :\n")

depart = np.zeros(len(PAGES))
depart[index["contact"]] = 1.0

for n in [1, 2, 5, 10, 30]:
    position = depart @ np.linalg.matrix_power(P, n)
    print(f"n={n:3d} : {position.round(4)}")

# exo 2.1
uniforme = np.ones(7) / 7
a = depart @ np.linalg.matrix_power(P, 30)
b = uniforme @ np.linalg.matrix_power(P, 30)
print("depuis contact  :", a)
print("depuis uniforme :", b)
print("écart maximal :", np.abs(a - b).max())

# exo 2.2
A_puits = A.copy()
A_puits[index["contact"]] = 0
P_puits = A_puits / np.maximum(A_puits.sum(axis=1, keepdims=True), 1)

v = np.ones(7) / 7
for n in [0, 1, 5, 10, 30, 100]:
    print("n =", n, ": masse =", round((v @ np.linalg.matrix_power(P_puits, n)).sum(), 4))


# == Etape 3 ===
print("\nEtape 3 :\n")

def pagerank(P, amortissement=0.85, iterations=200, tolerance=1e-12):
    n = P.shape[0]
    v = np.ones(n) / n
    for k in range(iterations):
        suivant = amortissement * (v @ P) + (1 - amortissement) / n
        if np.abs(suivant - v).max() < tolerance:
            return suivant, k + 1
        v = suivant
    return v, iterations

rangs, iterations = pagerank(P)
print(f"convergence en {iterations} itérations, somme = {rangs.sum():.10f}")
for nom, score in sorted(zip(PAGES, rangs), key=lambda couple: -couple[1]):
    print(f"  {nom:8s} {score:.4f}")

# exo 3.1
for nom in ["accueil", "tp"]:
    entrants = [d for d, a in LIENS if a == nom]
    print(nom, "rang :", rangs[index[nom]], "cité par :", entrants)
print("liens sortants de exos :", [a for d, a in LIENS if d == "exos"])

# exo 3.2
for d in [0.5, 0.85, 0.99]:
    r_d, it = pagerank(P, d)
    print("d =", d, ":", it, "itérations, écart :", r_d.max() - r_d.min())

# pagerank (erreur de normalisation)
P_colonnes = A / A.sum(axis=0, keepdims=True)
faux, _ = pagerank(P_colonnes)
print("lignes stochastiques :", np.allclose(P_colonnes.sum(axis=1), 1))
print("somme du résultat :", round(faux.sum(), 4))
print("classement correct :", [PAGES[i] for i in np.argsort(-rangs)])
print("classement faux :", [PAGES[i] for i in np.argsort(-faux)])

# implémentation de référence
import networkx as nx

G = nx.DiGraph()
G.add_nodes_from(PAGES)
G.add_edges_from(LIENS)
reference = nx.pagerank(G, alpha=0.85, tol=1e-12)
ecart = max(abs(reference[nom] - rangs[index[nom]]) for nom in PAGES)
print("écart maximal avec networkx :", ecart)

# === Etape 4 ===
print("\nEtape 4 :\n")

import unicodedata

CORPUS = """Maitre Corbeau, sur un arbre perche, tenait en son bec un fromage.
Maitre Renard, par l'odeur alleche, lui tint a peu pres ce langage :
He ! bonjour, Monsieur du Corbeau. Que vous etes joli ! que vous me semblez beau !
Sans mentir, si votre ramage se rapporte a votre plumage,
vous etes le Phenix des hotes de ces bois. A ces mots le Corbeau ne se sent pas de joie ;
et pour montrer sa belle voix, il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur, apprenez que tout flatteur
vit aux depens de celui qui l'ecoute : cette lecon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus, jura, mais un peu tard, qu'on ne l'y prendrait plus.
La Cigale, ayant chante tout l'ete, se trouva fort depourvue quand la bise fut venue :
pas un seul petit morceau de mouche ou de vermisseau.
Elle alla crier famine chez la Fourmi sa voisine,
la priant de lui preter quelque grain pour subsister jusqu'a la saison nouvelle.
Je vous paierai, lui dit-elle, avant l'aout, foi d'animal, interet et principal.
La Fourmi n'est pas preteuse : c'est la son moindre defaut.
Que faisiez-vous au temps chaud ? dit-elle a cette emprunteuse.
Nuit et jour a tout venant je chantais, ne vous deplaise.
Vous chantiez ? j'en suis fort aise. Eh bien ! dansez maintenant."""


def nettoyer(texte):
    sans_accent = "".join(
        c for c in unicodedata.normalize("NFD", texte.lower())
        if unicodedata.category(c) != "Mn"
    )
    return "".join(c if c.isalpha() and c.isascii() else " " for c in sans_accent)


propre = " ".join(nettoyer(CORPUS).split())
alphabet = sorted(set(propre))
position = {c: i for i, c in enumerate(alphabet)}
print("longueur du corpus :", len(propre))
print("alphabet :", len(alphabet), "symboles :", repr("".join(alphabet)))

comptes = np.zeros((len(alphabet), len(alphabet)))
for avant, apres in zip(propre, propre[1:]):
    comptes[position[avant], position[apres]] += 1

print("transitions :", int(comptes.sum()), "| cases non nulles :",
      int((comptes > 0).sum()), "sur", comptes.size)

sommes = comptes.sum(axis=1, keepdims=True)
M = np.divide(comptes, sommes, out=np.zeros_like(comptes), where=sommes > 0)

plt.figure(figsize=(6, 5))
plt.imshow(M, cmap="viridis")
plt.xticks(range(len(alphabet)), alphabet, fontsize=7)
plt.yticks(range(len(alphabet)), alphabet, fontsize=7)
plt.title("M[a, b] = probabilité que b suive a")
plt.colorbar()
plt.show()

# exo 4.1
for lettre in ["q", "u", " "]:
    ligne = M[position[lettre]]
    trois = np.argsort(-ligne)[:3]
    print("après", repr(lettre), ":", [(alphabet[i], float(ligne[i])) for i in trois])

#=== Etape 5 ===
print("\nEtape 5 :\n")

def generer(depart=" ", longueur=120, temperature=1.0, graine=0):
    tirage = np.random.default_rng(graine)
    sortie = [depart]
    for _ in range(longueur - 1):
        ligne = M[position[sortie[-1]]]
        if ligne.sum() == 0:
            sortie.append(" ")
            continue
        if temperature != 1.0:
            poids = np.where(ligne > 0, ligne ** (1 / temperature), 0.0)
            ligne = poids / poids.sum()
        sortie.append(alphabet[tirage.choice(len(alphabet), p=ligne)])
    return "".join(sortie)

print(repr(generer()))

# exo 5.1
for t in [0.3, 1.0, 3.0]:
    print("T =", t, ":", repr(generer(temperature=t)))

# exo 5.2
frequences = sommes.ravel() / sommes.sum()

marginale = 0
for p in frequences:
    if p > 0:
        marginale -= p * np.log2(p)

conditionnelle = 0
for i in range(len(alphabet)):
    for p in M[i]:
        if p > 0:
            conditionnelle -= frequences[i] * p * np.log2(p)

print("uniforme :", np.log2(len(alphabet)), "bits/caractère")
print("fréquences :", marginale, "bits/caractère")
print("bigrammes :", conditionnelle, "bits/caractère")
