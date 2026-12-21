import math

import matplotlib.pyplot as plt
import numpy as np

# === Etape 1 ===
print("\nEtape 1 :\n")

def f(x):
    return math.exp(math.sin(x))


def f_prime_exacte(x):
    return math.cos(x) * math.exp(math.sin(x))


x0 = 1.5
exacte = f_prime_exacte(x0)
print("dérivée exacte :", exacte)

for k in range(1, 17):
    h = 10.0 ** (-k)
    avant = (f(x0 + h) - f(x0)) / h
    centree = (f(x0 + h) - f(x0 - h)) / (2 * h)
    print(f"h=1e-{k:02d} : avant {abs(avant - exacte) / abs(exacte):.3e}"
          f"   centrée {abs(centree - exacte) / abs(exacte):.3e}")

# exo 1.1
eps = np.finfo(float).eps

meilleure_erreur_a = 1
for k in np.arange(6.0, 11.0, 0.05):
    h = 10.0 ** (-k)
    erreur = abs((f(x0 + h) - f(x0)) / h - exacte) / abs(exacte)
    if erreur < meilleure_erreur_a:
        meilleure_erreur_a = erreur
        h_a = h

meilleure_erreur_c = 1
for k in np.arange(3.0, 9.0, 0.05):
    h = 10.0 ** (-k)
    erreur = abs((f(x0 + h) - f(x0 - h)) / (2 * h) - exacte) / abs(exacte)
    if erreur < meilleure_erreur_c:
        meilleure_erreur_c = erreur
        h_c = h

print("avant : h =", h_a, "erreur :", meilleure_erreur_a, "sqrt(eps) =", math.sqrt(eps))
print("centrée : h =", h_c, "erreur :", meilleure_erreur_c, "eps**(1/3) =", eps ** (1 / 3))

#=== Etape 2 ===
print("\nEtape 2 :\n")

class Dual:
    """Un nombre a + b·ε avec ε² = 0 : b porte la dérivée."""

    def __init__(self, valeur, derivee=0.0):
        self.valeur = valeur
        self.derivee = derivee

    @staticmethod
    def _promouvoir(autre):
        """Un flottant est un dual de dérivée nulle : c'est une constante."""
        return autre if isinstance(autre, Dual) else Dual(autre)

    def __add__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur + autre.valeur, self.derivee + autre.derivee)

    __radd__ = __add__

    def __mul__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur * autre.valeur,
                    self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __sub__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur - autre.valeur, self.derivee - autre.derivee)

    def __rsub__(self, autre):
        return Dual._promouvoir(autre) - self

    def __pow__(self, n):
        return Dual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    def __repr__(self):
        return f"{self.valeur} + {self.derivee}·ε"


def sin(u):
    return Dual(math.sin(u.valeur), math.cos(u.valeur) * u.derivee)


def exp(u):
    return Dual(math.exp(u.valeur), math.exp(u.valeur) * u.derivee)


print(Dual(3.0, 1.0) * Dual(5.0, 1.0))

def g(x):
    return exp(sin(x))


resultat = g(Dual(x0, 1.0))
print("valeur  :", resultat.valeur)
print("dérivée :", resultat.derivee)
print("exacte  :", exacte)

# exo 2.1
print("écart absolu :", abs(resultat.derivee - exacte))
print("identiques bit à bit :", resultat.derivee == exacte)
print("meilleure différence finie centrée :", meilleure_erreur_c, "d'erreur relative")

# exo 2.2
def diviser(self, autre):
    autre = Dual._promouvoir(autre)
    return Dual(self.valeur / autre.valeur,
                (self.derivee * autre.valeur - self.valeur * autre.derivee) / autre.valeur ** 2)

Dual.__truediv__ = diviser

x = Dual(2.0, 1.0)
sortie = sin(x) / x
analytique = math.cos(2.0) / 2.0 - math.sin(2.0) / 2.0 ** 2
print("dual :", sortie.valeur, sortie.derivee)
print("analytique :", math.sin(2.0) / 2.0, analytique)
print("écart sur la dérivée :", abs(sortie.derivee - analytique))

#=== Etape 3 ===
print("\nEtape 3 :\n")

def gradient(fonction, point):
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(point.size):
        duaux = [Dual(valeur, 1.0 if j == i else 0.0)
                 for j, valeur in enumerate(point)]
        grad[i] = fonction(duaux).derivee
    return grad


def rosenbrock(v):
    """Vallée de Rosenbrock : minimum unique en (1, 1), où elle vaut 0."""
    x, y = v[0], v[1]
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2

# exo 3.1
def gradient_a_la_main(v):
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])

point = np.array([-1.2, 1.0])
print("automatique :", gradient(rosenbrock, point))
print("à la main :", gradient_a_la_main(point))
print("écart :", np.abs(gradient(rosenbrock, point) - gradient_a_la_main(point)))


def descente(fonction, depart, pas, iterations):
    v = np.array(depart, dtype=float)
    trajet = [v.copy()]
    for _ in range(iterations):
        v = v - pas * gradient(fonction, v)
        trajet.append(v.copy())
    return np.array(trajet)


for pas in [1e-4, 1e-3, 2e-3, 3e-3]:
    fin = descente(rosenbrock, [-1.2, 1.0], pas, 5000)[-1]
    print(f"pas={pas:g} : après 5000 itérations, f = {rosenbrock(fin):.6f}, point {fin.round(4)}")

# exo 3.2
from scipy.optimize import minimize

resultat = minimize(rosenbrock, [-1.2, 1.0], jac=lambda v: gradient(rosenbrock, v), method="BFGS")
print("BFGS :", resultat.nit, "itérations,", resultat.nfev, "évaluations")
print("point final :", resultat.x, "f =", resultat.fun)

# descentes de gradient
v = np.array([-1.2, 1.0])
for k in range(1, 7):
    v = v - 0.01 * gradient_a_la_main(v)
    print("itération", k, ": f =", rosenbrock(v))

w = np.array([1.0, 1.0])
for _ in range(2000):
    w = w - 0.01 * w
print("sur (x²+y²)/2, le même pas donne ||x|| =", np.linalg.norm(w))

#=== Etape 4 ===
print("\nEtape 4 :\n")

def descente_quadratique(c, pas, iterations=200, depart=(1.0, 1.0)):
    v = np.array(depart, dtype=float)
    for _ in range(iterations):
        v = v - pas * np.array([v[0], c * v[1]])
    return np.linalg.norm(v)

for c in [1.0, 30.0]:
    L = max(1.0, c)
    print(f"\nc={c:g}, L={L:g}, seuil 2/L = {2 / L:.6f}")
    for fraction in [0.5, 1.0, 1.9, 2.0, 2.05]:
        norme = descente_quadratique(c, fraction / L)
        print(f"  η = {fraction:.2f}/L : ||x|| après 200 itérations = {norme:.3e}")

# exo 4.1
for fraction in [1.9, 2.0, 2.05]:
    facteur = 1 - fraction
    print("η =", fraction, "/L : facteur =", facteur, ", |facteur| =", abs(facteur), ", après 200 itérations :", abs(facteur) ** 200, "fois le départ")

# exo 4.2
print("c | ||x|| final | facteur raide | facteur mou")
for c in [1.0, 10.0, 19.0, 30.0, 100.0]:
    eta = 1.9 / max(1.0, c)
    print(c, "|", descente_quadratique(c, eta), "|", 1 - eta * c, "|", 1 - eta * 1.0)


#=== Etape 5 ===
print("\nEtape 5 :\n")

def iterer(eta, depart=0.37, transitoire=20000, garder=200):
    """Renvoie les valeurs visitées une fois le régime établi, ou None si ça diverge."""
    x = depart
    for _ in range(transitoire):
        x = (1 - eta) * x + eta * x * x
        if not np.isfinite(x) or abs(x) > 1e8:
            return None
    visitees = []
    for _ in range(garder):
        x = (1 - eta) * x + eta * x * x
        visitees.append(x)
    return np.array(visitees)

for eta in [1.9, 2.01, 2.1, 2.44, 2.45, 2.55, 2.57, 2.8, 3.0, 3.0001]:
    valeurs = iterer(eta)
    if valeurs is None:
        print(f"η = {eta:6.4f} : diverge")
    else:
        distinctes = len(np.unique(np.round(valeurs, 8)))
        print(f"η = {eta:6.4f} : {distinctes:3d} valeur(s) distincte(s) en régime établi")

# exo 5.1
for eta in [1.99, 2.0, 2.01, 2.449, 2.45, 2.56, 2.569, 2.57, 3.0, 3.0001]:
    valeurs = iterer(eta)
    if valeurs is None:
        print("η =", eta, ": diverge")
    else:
        print("η =", eta, ":", len(np.unique(np.round(valeurs, 8))), "valeurs")

# exo 5.2
for eta in [1.5, 2.3, 2.8]:
    r = eta + 1
    A = -(eta + 1) / eta
    u = 0.37
    x = A * 0.37 + 1.0
    ecart = 0.0
    for _ in range(50):
        u = r * u * (1 - u)
        x = (1 - eta) * x + eta * x * x
        ecart = max(ecart, abs(x - (A * u + 1.0)))
    print("η =", eta, "(r =", str(r) + ") : écart maximal", ecart)