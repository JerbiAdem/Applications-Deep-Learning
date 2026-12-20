"""Référence des pompes sans deep learning : ACP et Isolation Forest.

Les deux apprennent le normal, on choisit les réglages avec l'AP sur la validation.

uv run python -m projet.pompes.reference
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

# fenêtre longue = voit mieux une dérive lente mais alerte plus tard
TAILLES = (10, 30, 60)
# toutes les tailles sont évaluées aux mêmes instants (après 59 s)
DEBUT_EVALUATION = max(TAILLES) - 1
VARIANCES_ACP = (0.90, 0.95, 0.99)    # part de variance gardée
ECHANTILLONS_IF = (256, 2048)         # fenêtres tirées pour chaque arbre
RECALAGES = (0, 30)                   # 0 = pas de recalage, 30 = étalonnage sur les 30 premières s

FICHIER_RETENU = config.CACHE / "pompes_reference.json"
FICHIER_TABLEAU = config.SORTIES / "pompes_reference_validation.csv"


def resume_fenetres(X):
    """Résumé d'une fenêtre : moyenne, écart-type et dernière valeur de chaque capteur."""
    return np.concatenate([X.mean(axis=1), X.std(axis=1), X[:, -1, :]], axis=1)


class ReferenceACP:
    """ACP sur les fenêtres normales, score = erreur de reconstruction."""

    def __init__(self, variance):
        self.acp = PCA(n_components=variance, svd_solver="full")

    def entrainer(self, X):
        self.acp.fit(X.reshape(len(X), -1))  # fenêtre aplatie
        return self

    def scores(self, X):
        plat = X.reshape(len(X), -1)
        reconstruit = self.acp.inverse_transform(self.acp.transform(plat))
        return ((plat - reconstruit) ** 2).mean(axis=1)


class ReferenceIF:
    """Isolation Forest sur le résumé des fenêtres."""

    def __init__(self, echantillons):
        self.foret = IsolationForest(n_estimators=300, max_samples=echantillons, random_state=config.POMPES_GRAINE)

    def entrainer(self, X):
        self.foret.fit(resume_fenetres(X))
        return self

    def scores(self, X):
        # score_samples est bas pour une anomalie, on prend l'opposé (score élevé = anomalie)
        return -self.foret.score_samples(resume_fenetres(X))


def construire(methode, parametre):
    return ReferenceACP(parametre) if methode == "ACP" else ReferenceIF(parametre)


def regler(parties):
    """Essaie toute la grille et calcule l'AP sur la validation."""
    lignes = []
    for recalage in RECALAGES:
        stats = donnees.statistiques(parties["train"], recalage)
        for taille in TAILLES:
            train = donnees.fenetres(parties["train"], taille, stats)
            val = donnees.fenetres(parties["val"], taille, stats)
            communs = val["t"] >= DEBUT_EVALUATION
            grille = [("ACP", v) for v in VARIANCES_ACP] + [("Isolation Forest", e) for e in ECHANTILLONS_IF]
            for methode, parametre in grille:
                debut = time.perf_counter()
                modele = construire(methode, parametre).entrainer(train["X"])
                y = val["y"][communs]
                ap = average_precision_score(y, modele.scores(val["X"][communs]))
                # part_anormale_val = AP d'un score au hasard
                lignes.append({"methode": methode, "recalage": recalage, "taille": taille, "parametre": parametre,
                               "ap_val": round(ap, 3), "part_anormale_val": round(y.mean(), 3),
                               "secondes": round(time.perf_counter() - debut, 1)})
                print(f"{methode:<17} recalage {recalage:>2} s  fenêtre {taille:>2} s  paramètre {parametre:<5}"
                      f"  AP val {ap:.3f}  (hasard {y.mean():.3f})")
    # tri stable : à égalité on garde l'ordre de la grille (le plus simple d'abord)
    return pd.DataFrame(lignes).sort_values("ap_val", ascending=False, kind="stable", ignore_index=True)


def charger_retenue():
    """Config retenue (dans le cache)."""
    return json.loads(FICHIER_RETENU.read_text(encoding="utf-8"))


def entrainer_retenue(parties):
    """Entraîne la config retenue, renvoie (modele, stats, taille)."""
    retenue = charger_retenue()
    stats = donnees.statistiques(parties["train"], retenue["recalage"])
    train = donnees.fenetres(parties["train"], retenue["taille"], stats)
    modele = construire(retenue["methode"], retenue["parametre"]).entrainer(train["X"])
    return modele, stats, retenue["taille"]


if __name__ == "__main__":
    parties = donnees.decouper()  # train et val seulement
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
