"""Référence sans deep learning des défauts rares : le SVM de texture quand scratches n'a que 15 images d'entraînement.

On reprend le SVM retenu pour les tôles (texture LBP + GLCM, C = 10, gamma = 1 / dimension, projet/toles/
reference_svm.py) et on le réentraîne sur l'entraînement réduit de reduction.py (mêmes 15 images de scratches que
YOLO, graine par graine). Quatre variantes, avec des réglages fixés (pas de nouvelle grille), pour que la perte
mesure la réduction seule :
- complet : le SVM retenu, tout l'entraînement ;
- reduit : le même SVM sur l'entraînement réduit ;
- class_weight : le même, avec class_weight="balanced" (chaque scratches pèse 12 fois plus qu'une autre image :
  pendant sans deep learning du suréchantillonnage de YOLO) ;
- prototypes : classe du centroïde le plus proche, sur les mêmes descripteurs standardisés (few-shot : une
  moyenne de 15 points est plus stable qu'une frontière apprise sur 15 points).
La règle de choix entre class_weight et prototypes est écrite dans projet/journal.md avant les mesures.

Même métrique que le deep learning (règle 5) : rappel scratches et accuracy de classification par tôle, sur les
mêmes 120 images de validation ; pour YOLO, la classe d'une tôle est celle de sa boîte au meilleur score
(evaluation.classes_par_tole). Le test n'est lu que par evaluer_test, appelée par test_final.py.

Lancer `uv run python -m projet.rares.reference_svm` (`--recalculer` refait aussi les prédictions YOLO : de 30 s
à 75 s environ selon le CPU).
"""
import json
import statistics
import sys
import time

import numpy as np
from sklearn.base import clone
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.rares.reduction import CLASSE_RARE, GRAINES, N_RARE, images_train_reduites, nom_variante
from projet.toles import evaluation, reference_svm

# Chemin défini ici et non dans config.py, comme toles_evaluation.json : pas de conflit avec les autres branches.
FICHIER = config.CACHE / "rares_svm.json"
VARIANTES = ("complet", "reduit", "class_weight", "prototypes")
SOLUTIONS_SVM = ("class_weight", "prototypes")  # dans l'ordre de simplicité (règle du journal)
# Poids YOLO comparés, graine par graine (ordre de GRAINES) : complet, réduit sans solution, solution retenue en #13.
SOLUTION_YOLO = "surech"
YOLO = {"complet": evaluation.MODELES_YOLO,
        "reduit": tuple(nom_variante(g, "base") for g in GRAINES),
        SOLUTION_YOLO: tuple(nom_variante(g, SOLUTION_YOLO) for g in GRAINES)}
K_RARE = tp.NEU_CLASSES.index(CLASSE_RARE)


# ==========================================================================
# 1. Données : descripteurs en cache, entraînement réduit choisi par nom d'image
# ==========================================================================
def donnees_train(graine=None) -> tuple:
    """(X, y) d'entraînement : complet si graine est None, sinon réduit comme pour YOLO (reduction.py)."""
    X, y, noms = reference_svm.descripteurs_train_val()["train"]
    if graine is None:
        return X, y
    garder = set(images_train_reduites(graine))
    # Garde-fou : un nom qui ne serait pas une clé des descripteurs serait perdu sans bruit par le masque.
    inconnus = garder - set(noms)
    if inconnus:
        raise ValueError(f"{len(inconnus)} images réduites absentes des descripteurs : {sorted(inconnus)[:3]}...")
    masque = np.array([n in garder for n in noms])
    if int(np.sum(y[masque] == K_RARE)) != N_RARE:
        raise ValueError(f"Entraînement réduit de la graine {graine} : pas {N_RARE} images {CLASSE_RARE}.")
    return X[masque], y[masque]


def donnees_val() -> tuple:
    """(images, vérités, X) de validation, dans l'ordre des images du jeu YOLO, pour que SVM et YOLO soient
    mesurés image par image sur les mêmes tôles."""
    images = evaluation.images_val()
    vrais = evaluation.verites(images)
    X, y, noms = reference_svm.descripteurs_train_val()["val"]
    ordre = [noms.index(im.stem) for im in images]
    # Garde-fou : la classe du SVM (dossier de classification) et celle de la tôle (nom de l'image) concordent.
    if [int(y[i]) for i in ordre] != [classe for _, classe, _ in vrais]:
        raise ValueError("Étiquettes du SVM et des tôles différentes sur la validation.")
    return images, vrais, X[ordre]


# ==========================================================================
# 2. Variantes, réglages fixés
# ==========================================================================
def _jeu() -> str:
    return reference_svm.charger_reglages()["svm"]["retenu"]["jeu"]


def entrainer_variante(variante: str, graine: int):
    """Modèle de la variante pour une graine. complet ne dépend pas de la graine (SVC est déterministe)."""
    r = reference_svm.charger_reglages()["svm"]["retenu"]
    X, y = donnees_train(None if variante == "complet" else graine)
    # On part du pipeline exact du SVM retenu (StandardScaler appris sur cet entraînement + SVC) : seule l'option
    # étudiée change d'une variante à l'autre.
    modele = reference_svm.entrainer_svm(r["jeu"], r["C"], r["gamma_x_dim"], X, y)
    Xj = X[:, reference_svm.JEUX_DESCRIPTEURS[r["jeu"]]]
    if variante == "class_weight":
        # "balanced" : poids n_images / (n_classes × n_classe) = 915 / (6 × 15) = 10.17 pour scratches et
        # 915 / (6 × 180) = 0.847 pour les autres classes, soit 12 fois plus (180 / 15) pour scratches.
        modele = clone(modele).set_params(svc__class_weight="balanced").fit(Xj, y)
    elif variante == "prototypes":
        modele = make_pipeline(StandardScaler(), NearestCentroid()).fit(Xj, y)
    elif variante not in ("complet", "reduit"):
        raise ValueError(f"Variante inconnue : {variante}")
    return modele


def predire_variante(modele, X) -> np.ndarray:
    return reference_svm.predire_svm(modele, _jeu(), X)


def mesures_svm(vrais, X) -> dict:
    """{variante: [classification par graine]} : accuracy, rappel par classe, matrice (evaluation.classification)."""
    return {v: [evaluation.classification(vrais, predire_variante(entrainer_variante(v, g), X)) for g in GRAINES]
            for v in VARIANTES}


def mesures_yolo(images, vrais) -> dict:
    """{variante: [classification par graine]} pour les YOLO complet, réduit et solution retenue (CPU, conf 0.01)."""
    return {v: [evaluation.classification(vrais, evaluation.classes_par_tole(evaluation.predire_yolo(n, images)))
                for n in noms] for v, noms in YOLO.items()}


# ==========================================================================
# 3. Synthèse : moyenne ± écart-type, pertes et gains graine par graine, choix selon la règle
# ==========================================================================
def _moy(v) -> str:
    return f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}"


def _valeurs(resultats, variante, metrique) -> list:
    if metrique == "accuracy":
        return [r["accuracy"] for r in resultats[variante]]
    return [r["rappel_par_classe"][metrique] for r in resultats[variante]]


def comparer(resultats: dict, a: str, b: str, metrique: str) -> dict:
    """Différence a - b graine par graine, au format de detecteur.comparaison_rares."""
    va, vb = _valeurs(resultats, a, metrique), _valeurs(resultats, b, metrique)
    diff = [x - y for x, y in zip(va, vb)]
    return {a: va, b: vb, "difference": diff, "moyenne": statistics.mean(diff), "ecart_type": statistics.stdev(diff)}


def choisir(svm: dict) -> dict:
    """Règle du journal : meilleur rappel scratches moyen ; si l'écart est sous l'écart-type de la différence
    appariée, la plus simple (class_weight)."""
    c = comparer(svm, "class_weight", "prototypes", CLASSE_RARE)
    if c["moyenne"] >= 0 or abs(c["moyenne"]) < c["ecart_type"]:
        retenue = "class_weight"
    else:
        retenue = "prototypes"
    return {"retenue": retenue, "ecart": c["moyenne"], "ecart_type_difference": c["ecart_type"],
            "difference": c["difference"]}


def _part_regagnee(resultats, solution) -> float:
    perte = statistics.mean(comparer(resultats, "complet", "reduit", CLASSE_RARE)["difference"])
    gain = statistics.mean(comparer(resultats, solution, "reduit", CLASSE_RARE)["difference"])
    return gain / perte if perte else float("nan")


def afficher_comparaison(nom: str, resultats: dict, solution: str) -> None:
    print(f"{nom} : complet contre {CLASSE_RARE} réduit, graines {list(GRAINES)}, validation "
          "(perte = complet - réduit, moyenne ± écart-type ddof=1) :")
    for m in ["accuracy", CLASSE_RARE] + [c for c in tp.NEU_CLASSES if c != CLASSE_RARE]:
        c = comparer(resultats, "complet", "reduit", m)
        print(f"  {m:<16} complet {' / '.join(f'{v:.3f}' for v in c['complet'])} -> {_moy(c['complet'])} | "
              f"réduit {' / '.join(f'{v:.3f}' for v in c['reduit'])} -> {_moy(c['reduit'])} | "
              f"perte {' / '.join(f'{v:+.3f}' for v in c['difference'])} -> {_moy(c['difference'])}")
    g = comparer(resultats, solution, "reduit", CLASSE_RARE)
    part = _part_regagnee(resultats, solution)
    # Sans perte moyenne (YOLO en classification par tôle), « part de la perte regagnée » n'a pas de sens.
    texte = "aucune perte à regagner" if np.isnan(part) else f"soit {part:.0%} de la perte regagnée"
    print(f"  gain de {solution} sur le rappel {CLASSE_RARE} : {' / '.join(f'{v:+.3f}' for v in g['difference'])}"
          f" -> {_moy(g['difference'])}, {texte}")


def afficher_tableau(svm: dict, yolo: dict, retenue: str) -> None:
    print(f"\nTableau final (validation, 120 tôles, 3 graines ; rappel {CLASSE_RARE} et accuracy par tôle) :")
    print(f"  {'Système':<34}{'rappel ' + CLASSE_RARE:>22}{'accuracy':>20}")
    lignes = [("SVM complet", svm, "complet"), ("SVM réduit", svm, "reduit"),
              ("SVM réduit + class_weight", svm, "class_weight"), ("SVM réduit + prototypes", svm, "prototypes"),
              ("YOLO complet", yolo, "complet"), ("YOLO réduit (base)", yolo, "reduit"),
              (f"YOLO réduit + {SOLUTION_YOLO}", yolo, SOLUTION_YOLO)]
    for nom, res, v in lignes:
        marque = " (retenue)" if (res is svm and v == retenue) or (res is yolo and v == SOLUTION_YOLO) else ""
        print(f"  {nom + marque:<34}{_moy(_valeurs(res, v, CLASSE_RARE)):>22}{_moy(_valeurs(res, v, 'accuracy')):>20}")


def afficher_matrices(svm: dict) -> None:
    for v in VARIANTES:
        mc = np.sum([np.array(r["matrice"]) for r in svm[v]], axis=0)
        print(f"  SVM {v}, matrice sommée sur les 3 graines (lignes : vraie classe ; colonnes : prédite, "
              "puis « aucune »)")
        for c, ligne in zip(tp.NEU_CLASSES, mc):
            print(f"    {c:<16}" + "".join(f"{int(n):>4}" for n in ligne))


# ==========================================================================
# 4. Validation (cache) et test (test_final.py)
# ==========================================================================
def evaluer_validation(recalculer_yolo: bool = False) -> dict:
    """Mesure tout sur la validation et l'écrit dans rares_svm.json. Le SVM est toujours recalculé (quelques
    secondes) et comparé au cache ; les prédictions YOLO (CPU, 9 modèles) sont relues du cache sauf demande."""
    images, vrais, X = donnees_val()
    svm = mesures_svm(vrais, X)
    ancien = json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else None
    if ancien and ancien["svm"] != svm:
        raise ValueError(f"Le SVM ne redonne pas les résultats de {FICHIER} : à examiner avant de l'écraser.")
    yolo = ancien["yolo"] if ancien and not recalculer_yolo else mesures_yolo(images, vrais)
    resultats = {"graines": list(GRAINES), "classe_rare": CLASSE_RARE, "solution_yolo": SOLUTION_YOLO,
                 "svm": svm, "yolo": yolo, "choix": choisir(svm)}
    FICHIER.write_text(json.dumps(resultats, indent=1, ensure_ascii=False), encoding="utf-8")
    return resultats


def evaluer_test(images, avec_yolo: bool = True) -> dict:
    """Applique aux images que test_final.py lui passe les variantes fixées sur la validation, SANS rien régler.

    SVM complet, réduit et solution retenue (lue dans rares_svm.json), réentraînés sur l'entraînement seul pour
    chaque graine (déterministe) ; YOLO complet, réduit et surech si avec_yolo. Renvoie, pour chaque système et
    chaque graine, la classification par tôle et les classes prédites (pour comparer deux relances).
    """
    retenue = json.loads(FICHIER.read_text(encoding="utf-8"))["choix"]["retenue"]
    vrais = evaluation.verites(images)
    X = reference_svm.descripteurs(images)  # recalculés depuis les images : rien ne vient d'un cache de test

    def mesure(y_pred):
        return {"classification": evaluation.classification(vrais, y_pred), "predictions": y_pred.tolist()}

    sortie = {"svm": {v: [mesure(predire_variante(entrainer_variante(v, g), X)) for g in GRAINES]
                      for v in ("complet", "reduit", retenue)}, "svm_retenue": retenue}
    if avec_yolo:
        sortie["yolo"] = {v: [mesure(evaluation.classes_par_tole(evaluation.predire_yolo(n, images))) for n in noms]
                          for v, noms in YOLO.items()}
    return sortie


def afficher(resultats: dict) -> None:
    svm, yolo, choix = resultats["svm"], resultats["yolo"], resultats["choix"]
    afficher_comparaison("SVM", svm, choix["retenue"])
    afficher_comparaison("YOLO (classe de la boîte au meilleur score)", yolo, SOLUTION_YOLO)
    print(f"\nChoix (règle du journal) : class_weight - prototypes sur le rappel {CLASSE_RARE} = "
          f"{' / '.join(f'{v:+.3f}' for v in choix['difference'])} -> {choix['ecart']:+.3f}, écart-type "
          f"{choix['ecart_type_difference']:.3f} ; retenue : {choix['retenue']}")
    afficher_tableau(svm, yolo, choix["retenue"])
    print()
    afficher_matrices(svm)


if __name__ == "__main__":
    debut = time.time()
    afficher(evaluer_validation(recalculer_yolo="--recalculer" in sys.argv))
    print(f"\nDurée : {time.time() - debut:.0f} s ; résultats dans {FICHIER.name}")
