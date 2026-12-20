"""Choix du seuil qui coûte le moins cher sur la validation.

Score élevé = défaut, on alerte si score >= seuil.
"""
import numpy as np


def cout(y_vrai, y_alerte, cout_fn: float, cout_fp: float) -> float:
    """cout_fn × défauts ratés + cout_fp × fausses alertes (1 = défaut / alerte)."""
    y_vrai, y_alerte = np.asarray(y_vrai).astype(bool), np.asarray(y_alerte).astype(bool)
    fn = np.sum(y_vrai & ~y_alerte)
    fp = np.sum(~y_vrai & y_alerte)
    return float(cout_fn * fn + cout_fp * fp)


def seuil_cout_minimal(scores, y_vrai, cout_fn: float, cout_fp: float) -> dict:
    """On teste chaque score comme seuil (+inf = jamais d'alerte) et on garde le moins cher.
    Si égalité on garde le seuil le plus haut."""
    scores = np.asarray(scores, dtype=float)
    y_vrai = np.asarray(y_vrai).astype(bool)
    if scores.ndim != 1 or scores.shape != y_vrai.shape or len(scores) == 0:
        raise ValueError("scores et y_vrai doivent être deux vecteurs non vides de même longueur.")
    if cout_fn < 0 or cout_fp < 0:
        raise ValueError("Les coûts doivent être positifs ou nuls.")

    # tri décroissant : baisser le seuil = alerter sur un exemple de plus
    ordre = np.argsort(-scores, kind="stable")
    s, y = scores[ordre], y_vrai[ordre]
    vp_cumul = np.cumsum(y)    # défauts trouvés sur les k premiers
    fp_cumul = np.cumsum(~y)   # fausses alertes sur les k premiers
    n_defauts = int(y.sum())

    # les exemples à score égal passent ensemble, on prend la dernière position de chaque valeur
    dernier = np.r_[s[1:] != s[:-1], True]
    seuils = np.r_[np.inf, s[dernier]]
    fn = np.r_[n_defauts, n_defauts - vp_cumul[dernier]]
    fp = np.r_[0, fp_cumul[dernier]]
    couts = cout_fn * fn + cout_fp * fp

    i = int(np.argmin(couts))  # seuils décroissants donc premier min = seuil le plus haut
    return {"seuil": float(seuils[i]), "cout": float(couts[i]), "fn": int(fn[i]), "fp": int(fp[i]),
            "cout_par_exemple": float(couts[i] / len(scores))}


def alerter(scores, seuil: float) -> np.ndarray:
    """1 = alerte, avec le seuil choisi sur la validation."""
    return (np.asarray(scores, dtype=float) >= seuil).astype(int)


if __name__ == "__main__":
    # petit exemple à vérifier à la main
    _scores = [0.9, 0.8, 0.6, 0.4, 0.3, 0.1]
    _y = [1, 0, 1, 0, 1, 0]
    for _fn, _fp in [(1, 1), (100, 1), (1, 100)]:
        print(f"cout_fn={_fn:>3}, cout_fp={_fp:>3} ->", seuil_cout_minimal(_scores, _y, _fn, _fp))
