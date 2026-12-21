import matplotlib.cbook as cbook
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

with cbook.get_sample_data("grace_hopper.jpg") as fichier:
    image = Image.open(fichier).convert("L")

# === Etape 1 ===
print("\nEtape 1 :\n")
A = np.asarray(image, dtype=float)

print("forme :", A.shape)
print("intensités : de", A.min(), "à", A.max())
print("nombre de coefficients :", A.size)

# exo 1.1
print("rang :", np.linalg.matrix_rank(A), "sur", min(A.shape), "possible")

plt.imshow(A, cmap="gray")
plt.title("A, une matrice 600 x 512")
plt.axis("off")
plt.show()

# === Etape 2 ===
print("\nEtape 2 :\n")

U, S, Vt = np.linalg.svd(A, full_matrices=False)
print("U :", U.shape, " S :", S.shape, " Vt :", Vt.shape)
print("cinq plus grandes valeurs singulières :", S[:5].round(1))
print("cinq plus petites :", S[-5:].round(2))

plt.semilogy(S)
plt.xlabel("indice de la valeur singulière")
plt.ylabel("valeur singulière (échelle logarithmique)")
plt.title("Le spectre décroît de quatre ordres de grandeur")
plt.show()

# exo 2.1
total = np.sum(S ** 2)
for k in [1, 10, 50]:
    print(k, "premières :", np.sum(S[:k] ** 2) / total)

# === Etape 3 ===
print("\nEtape 3 :\n")
def reconstruire(k):
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]

figure, axes = plt.subplots(1, 4, figsize=(12, 4))
for ax, k in zip(axes, [1, 5, 20, 100]):
    ax.imshow(reconstruire(k), cmap="gray")
    ax.set_title(f"k = {k}")
    ax.axis("off")
plt.show()

# exo 3.1
norme = np.linalg.norm(A)
for k in [1, 5, 10, 20, 50, 100, 200]:
    mesuree = np.linalg.norm(A - reconstruire(k)) / norme
    theorique = np.sqrt(np.sum(S[k:] ** 2)) / norme
    print(k, "mesurée :", mesuree, "théorique :", theorique)

# erreur relative
faux = U[:, :20] @ np.diag(S[:20]) @ Vt.T[:20, :]
bon = reconstruire(20)
print("mêmes formes :", faux.shape == bon.shape)
print("erreur du faux :", np.linalg.norm(A - faux) / norme)
print("erreur du bon :", np.linalg.norm(A - bon) / norme)


# === Etape 4 ===
print("\nEtape 4 :\n")
m, n = A.shape
print("coefficients de A :", m * n)
for k in [10, 50, 100, 200, 300]:
    stockes = k * (m + n + 1)
    print(f"k={k:4d}  stockés = {stockes:7d}  ratio = {stockes / (m * n):.2f}")

# exo 4.1
seuil = (m * n) / (m + n + 1)
print("k* =", seuil)

for cible in [0.10, 0.05, 0.01]:
    for k in range(1, len(S)):
        erreur = np.sqrt(np.sum(S[k:] ** 2)) / norme
        if erreur < cible:
            break
    print("erreur <", cible, "dès k =", k, "erreur :", erreur, "stockage :", k * (m + n + 1) / (m * n))

# === Etape 5 ===
print("\nEtape 5 :\n")

generateur = np.random.default_rng(0)
B = generateur.normal(size=(200, 3)) @ generateur.normal(size=(3, 150))
bruit = generateur.normal(scale=0.5, size=(200, 150))

for nom, M in [("sans bruit", B), ("avec bruit", B + bruit)]:
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{nom:11s} : six premières {s[:6].round(2)}  rang calculé {np.linalg.matrix_rank(M)}")

# exo 5.1
s_bruit = np.linalg.svd(B + bruit, compute_uv=False)
print("rang = 3 :", s_bruit[:6] / s_bruit[1:7])

# === Etape 6 ===
print("\nEtape 6 :\n")

import time

def puissance_iteree(M, iterations=100, graine=0):
    rng = np.random.default_rng(graine)
    v = rng.normal(size=M.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iterations):
        v = M.T @ (M @ v)
        v /= np.linalg.norm(v)
    return np.linalg.norm(M @ v)

debut = time.perf_counter()
np.linalg.svd(A, full_matrices=False)
temps_svd = time.perf_counter() - debut

debut = time.perf_counter()
sigma1 = puissance_iteree(A)
temps_puissance = time.perf_counter() - debut

print(f"svd complet      : {temps_svd * 1000:.0f} ms")
print(f"puissance itérée : {temps_puissance * 1000:.0f} ms")
print(f"σ₁ exact {S[0]:.4f} | σ₁ par puissance itérée {sigma1:.4f}")

# ex 6.1
for iterations in [1, 5, 10, 50]:
    estimation = puissance_iteree(A, iterations)
    print(iterations, "itérations :", abs(estimation - S[0]) / S[0])

# ex 6.2
plein = 768 * 768
factorise = 8 * (768 + 768)
print("plein :", plein, "factorisé :", factorise, "ratio :", factorise / plein)