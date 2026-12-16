"""Choix d'un seuil par minimisation du coût attendu sur la validation. Propriétaire : P2.

Utilisé par les trois parties : tôles (défaut manqué / fausse alerte), défauts rares (seuil propre à la classe
rare) et pompes (panne non vue / intervention inutile). Les valeurs des coûts ne sont pas ici : elles sont
décidées à trois et écrites dans config.py, puis passées en paramètre.

Convention : un score élevé veut dire « défaut » (ou « anomalie »), et on alerte quand score >= seuil.
Le seuil se règle sur la VALIDATION uniquement ; on l'applique ensuite tel quel au test.
"""
import numpy as np


def cout(y_vrai, y_alerte, cout_fn: float, cout_fp: float) -> float:
    """Coût total d'une décision : cout_fn × (défauts ratés) + cout_fp × (fausses alertes).

    y_vrai : 1 = défaut, 0 = sain. y_alerte : 1 = on alerte, 0 = on laisse passer.
    """
    y_vrai, y_alerte = np.asarray(y_vrai).astype(bool), np.asarray(y_alerte).astype(bool)
    fn = np.sum(y_vrai & ~y_alerte)
    fp = np.sum(~y_vrai & y_alerte)
    return float(cout_fn * fn + cout_fp * fp)


def seuil_cout_minimal(scores, y_vrai, cout_fn: float, cout_fp: float) -> dict:
    """Seuil qui minimise cout_fn × FN + cout_fp × FP sur les données fournies (la validation).

    Les seuils essayés sont tous les scores observés, plus +inf (n'alerter jamais) : entre deux scores
    observés, les décisions ne changent pas, donc aucun autre seuil ne peut faire mieux.

    Renvoie {"seuil", "cout", "fn", "fp", "cout_par_exemple"}. En cas d'égalité, on garde le seuil le plus haut,
    c'est-à-dire celui qui déclenche le moins d'alertes pour le même coût.
    """
    scores = np.asarray(scores, dtype=float)
    y_vrai = np.asarray(y_vrai).astype(bool)
    if scores.ndim != 1 or scores.shape != y_vrai.shape or len(scores) == 0:
        raise ValueError("scores et y_vrai doivent être deux vecteurs non vides de même longueur.")
    if cout_fn < 0 or cout_fp < 0:
        raise ValueError("Les coûts doivent être positifs ou nuls.")

    # Scores triés du plus grand au plus petit : abaisser le seuil revient à alerter sur un exemple de plus.
    ordre = np.argsort(-scores, kind="stable")
    s, y = scores[ordre], y_vrai[ordre]
    vp_cumul = np.cumsum(y)    # défauts détectés si on alerte sur les k premiers
    fp_cumul = np.cumsum(~y)   # fausses alertes si on alerte sur les k premiers
    n_defauts = int(y.sum())

    # Pour un seuil égal à un score, on alerte sur TOUS les exemples ayant ce score : on prend donc la dernière
    # position de chaque valeur distincte.
    dernier = np.r_[s[1:] != s[:-1], True]
    seuils = np.r_[np.inf, s[dernier]]
    fn = np.r_[n_defauts, n_defauts - vp_cumul[dernier]]
    fp = np.r_[0, fp_cumul[dernier]]
    couts = cout_fn * fn + cout_fp * fp

    i = int(np.argmin(couts))  # premier minimum = seuil le plus haut, puisque les seuils sont décroissants
    return {"seuil": float(seuils[i]), "cout": float(couts[i]), "fn": int(fn[i]), "fp": int(fp[i]),
            "cout_par_exemple": float(couts[i] / len(scores))}


def alerter(scores, seuil: float) -> np.ndarray:
    """Décision appliquée avec un seuil déjà choisi sur la validation : 1 = alerte."""
    return (np.asarray(scores, dtype=float) >= seuil).astype(int)


if __name__ == "__main__":
    # Petit exemple vérifiable à la main : 3 défauts (1) et 3 tôles saines (0).
    _scores = [0.9, 0.8, 0.6, 0.4, 0.3, 0.1]
    _y = [1, 0, 1, 0, 1, 0]
    for _fn, _fp in [(1, 1), (100, 1), (1, 100)]:
        print(f"cout_fn={_fn:>3}, cout_fp={_fp:>3} ->", seuil_cout_minimal(_scores, _y, _fn, _fp))
