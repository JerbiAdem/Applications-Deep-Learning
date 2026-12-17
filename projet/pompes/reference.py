"""Partie 3, pompes : référence sans deep learning, réglée sur la validation.

Deux méthodes classiques, entraînées sur le fonctionnement normal seul (le découpage de donnees.py) :
- ACP : on garde les directions qui expliquent l'essentiel de la variance des fenêtres normales, puis on
  reconstruit chaque fenêtre à partir d'elles. Le score est l'erreur de reconstruction : une fenêtre anormale
  sort des directions apprises et se reconstruit mal. C'est la version linéaire de l'autoencodeur (#15).
- Isolation Forest : des coupures au hasard isolent vite un point atypique. On l'applique à un résumé de chaque
  fenêtre (moyenne, écart-type et dernière valeur de chaque capteur).

Les hyperparamètres (recalage, taille de fenêtre, part de variance, taille des échantillons) se choisissent par l'AP
(aire sous la courbe précision-rappel) sur les fenêtres de VALIDATION, toutes évaluées sur les mêmes instants. L'AP
compare les scores sans choisir de
seuil ; le seuil, lui, viendra des coûts (#16). Le test n'est jamais lu ici.

Lancer `uv run python -m projet.pompes.reference` refait le réglage, écrit le tableau complet dans
projet/sorties/ et la configuration retenue dans projet/cache/pompes_reference.json.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from projet import config
from projet.pompes import donnees

# Grilles essayées. Tailles de fenêtre : 10 s, 30 s et 60 s. Une fenêtre longue voit mieux une dérive lente, mais
# elle met plus de temps à se remplir d'instants anormaux, donc à alerter.
TAILLES = (10, 30, 60)
# Comparaison équitable : toutes les tailles sont évaluées sur les mêmes instants. Une fenêtre de 60 s ne peut se
# terminer qu'à la 60e seconde d'une expérience ; on écarte donc, pour toutes les tailles, les instants situés
# avant cette position (les 59 premières secondes de chaque expérience de validation).
DEBUT_EVALUATION = max(TAILLES) - 1
VARIANCES_ACP = (0.90, 0.95, 0.99)    # part de variance gardée par l'ACP
ECHANTILLONS_IF = (256, 2048)         # nombre de fenêtres tirées pour construire chaque arbre
RECALAGES = (0, 30)                   # 0 : pas de recalage ; 30 : étalonnage sur les 30 premières s (donnees.recaler)

FICHIER_RETENU = config.CACHE / "pompes_reference.json"
FICHIER_TABLEAU = config.SORTIES / "pompes_reference_validation.csv"


def resume_fenetres(X):
    """Résumé d'une fenêtre pour l'Isolation Forest : moyenne, écart-type et dernière valeur de chaque capteur.

    X : (n, taille, 8) -> (n, 24). Un arbre coupe sur une variable à la fois : 24 nombres qui ont un sens valent
    mieux que taille × 8 valeurs brutes.
    """
    return np.concatenate([X.mean(axis=1), X.std(axis=1), X[:, -1, :]], axis=1)


class ReferenceACP:
    """ACP apprise sur les fenêtres normales ; score = erreur quadratique moyenne de reconstruction."""

    def __init__(self, variance):
        self.acp = PCA(n_components=variance, svd_solver="full")

    def entrainer(self, X):
        self.acp.fit(X.reshape(len(X), -1))  # chaque fenêtre aplatie en un vecteur de taille × 8 nombres
        return self

    def scores(self, X):
        plat = X.reshape(len(X), -1)
        reconstruit = self.acp.inverse_transform(self.acp.transform(plat))
        return ((plat - reconstruit) ** 2).mean(axis=1)


class ReferenceIF:
    """Isolation Forest sur le résumé des fenêtres ; score élevé = fenêtre facile à isoler, donc atypique."""

    def __init__(self, echantillons):
        self.foret = IsolationForest(n_estimators=300, max_samples=echantillons, random_state=config.POMPES_GRAINE)

    def entrainer(self, X):
        self.foret.fit(resume_fenetres(X))
        return self

    def scores(self, X):
        # score_samples est d'autant plus BAS que le point est atypique : on prend l'opposé, pour suivre la
        # convention commune du projet (score élevé = anomalie, voir couts.py).
        return -self.foret.score_samples(resume_fenetres(X))


def construire(methode, parametre):
    """Crée le modèle d'une configuration de la grille."""
    return ReferenceACP(parametre) if methode == "ACP" else ReferenceIF(parametre)


def regler(parties):
    """Essaie toute la grille : entraînement sur le normal, AP sur la validation. Renvoie le tableau trié."""
    lignes = []
    for recalage in RECALAGES:
        stats = donnees.statistiques(parties["train"], recalage)  # sur l'entraînement seul
        for taille in TAILLES:
            train = donnees.fenetres(parties["train"], taille, stats)
            val = donnees.fenetres(parties["val"], taille, stats)
            communs = val["t"] >= DEBUT_EVALUATION  # mêmes instants évalués pour toutes les tailles
            grille = [("ACP", v) for v in VARIANCES_ACP] + [("Isolation Forest", e) for e in ECHANTILLONS_IF]
            for methode, parametre in grille:
                debut = time.perf_counter()
                modele = construire(methode, parametre).entrainer(train["X"])
                y = val["y"][communs]
                ap = average_precision_score(y, modele.scores(val["X"][communs]))
                # part_anormale_val : l'AP qu'obtiendrait un score au hasard, sur les instants évalués.
                lignes.append({"methode": methode, "recalage": recalage, "taille": taille, "parametre": parametre,
                               "ap_val": round(ap, 3), "part_anormale_val": round(y.mean(), 3),
                               "secondes": round(time.perf_counter() - debut, 1)})
                print(f"{methode:<17} recalage {recalage:>2} s  fenêtre {taille:>2} s  paramètre {parametre:<5}"
                      f"  AP val {ap:.3f}  (hasard {y.mean():.3f})")
    # Tri stable : à AP égale, on garde l'ordre de la grille, donc sans recalage (plus simple), la fenêtre la plus
    # courte (alerte plus tôt) et la part de variance la plus faible (modèle plus simple).
    return pd.DataFrame(lignes).sort_values("ap_val", ascending=False, kind="stable", ignore_index=True)


def charger_retenue():
    """Configuration retenue, lue dans le cache versionné : run.py et test_final.py ne refont pas le réglage."""
    return json.loads(FICHIER_RETENU.read_text(encoding="utf-8"))


def entrainer_retenue(parties):
    """Entraîne la configuration retenue sur l'entraînement. Renvoie (modele, stats, taille).

    stats contient aussi le recalage : donnees.fenetres(segments, taille, stats) prépare n'importe quelle partie
    exactement comme l'entraînement.
    """
    retenue = charger_retenue()
    stats = donnees.statistiques(parties["train"], retenue["recalage"])
    train = donnees.fenetres(parties["train"], retenue["taille"], stats)
    modele = construire(retenue["methode"], retenue["parametre"]).entrainer(train["X"])
    return modele, stats, retenue["taille"]


if __name__ == "__main__":
    parties = donnees.decouper()  # entraînement et validation seulement
    tableau = regler(parties)
    FICHIER_TABLEAU.parent.mkdir(exist_ok=True)
    tableau.to_csv(FICHIER_TABLEAU, index=False)

    meilleure = tableau.iloc[0]
    retenue = {"methode": meilleure["methode"], "recalage": int(meilleure["recalage"]),
               "taille": int(meilleure["taille"]),
               "parametre": float(meilleure["parametre"]) if meilleure["methode"] == "ACP"
               else int(meilleure["parametre"]),
               "ap_val": float(meilleure["ap_val"]), "graine": config.POMPES_GRAINE}
    FICHIER_RETENU.parent.mkdir(exist_ok=True)
    FICHIER_RETENU.write_text(json.dumps(retenue, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nClassement sur la validation :")
    print(tableau.to_string(index=False))
    print(f"\nRetenue : {retenue}")
