"""Seul module qui lit le test (#20). Propriétaire : P2.

Tout ce qui est mesuré ici est décidé AVANT de lire le test et écrit dans ce fichier (« configuration
pré-enregistrée ») : modèles, seuils (lus dans les caches de la validation), système recommandé, solution retenue
pour les défauts rares. Le test ne sert qu'à mesurer, jamais à choisir ou régler.

Une seule lecture : tant que TEST_OUVERT vaut False, main() n'affiche que la configuration et ne touche pas au
test. On le passe à True dans un commit à part, à la date prévue : l'historique Git montre que rien n'a changé
ensuite. La première lecture est enregistrée dans projet/cache/test_final.json ; une relance (run.py, correcteur)
recalcule les mêmes chiffres et vérifie qu'ils sont identiques à ceux de cette première lecture.

Vérifier le code sans lire le test (les chiffres sont alors ceux de la VALIDATION, déjà connus) :
    uv run python -m projet.test_final --essai-sur-val
"""
import json
import statistics
import subprocess
import sys
import time

import pandas as pd

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp

TEST_OUVERT = False

# ==========================================================================
# Configuration pré-enregistrée (figée avant le test)
# ==========================================================================
# Tôles : le YOLO retenu et ses deux répétitions (moyenne ± écart-type), à 416 px comme à l'entraînement.
MODELES_YOLO = ("yolo_complet", "yolo_complet_g1", "yolo_complet_g2")
IMGSZ = 416
# Système recommandé pour la ligne : l'hybride (YOLO localise, le SVM nomme le type). Il est le moins cher sur la
# validation et son classement ne change dans aucun jeu de coûts essayé (toles/evaluation.py). On rapporte quand
# même YOLO seul et la référence sans deep learning, pour comparaison.
SYSTEME_RECOMMANDE = "hybride"
# Défauts rares : solution retenue sur la VALIDATION, avant le test, par la règle écrite dans projet/journal.md
# (« Notes sur les défauts rares, solutions », note (a), PR #43) : augm (0.770) et surech (0.760) sont à égalité
# dans le bruit des graines, on retient donc la plus simple, le suréchantillonnage. Constante écrite à la main et
# non recalculée : un calcul « meilleure moyenne » sans départage donnerait augm, contre la règle du journal.
SOLUTION_RARE_RETENUE = "surech"
FICHIER = config.CACHE / "test_final.json"


def _moy(valeurs) -> str:
    return f"{statistics.mean(valeurs):.3f} ± {statistics.stdev(valeurs):.3f}" if len(valeurs) > 1 else f"{valeurs[0]:.3f}"


def _csv(nom, lignes, partie):
    chemin = config.SORTIES / f"{partie}_{nom}.csv"
    config.SORTIES.mkdir(exist_ok=True)
    pd.DataFrame(lignes).to_csv(chemin, index=False)
    print(f"  -> {chemin.relative_to(config.RACINE)}")


# ==========================================================================
# Détection : mAP@0.5 par poids sur une partie
# ==========================================================================
def _map(nom_poids: str, partie: str) -> dict:
    """mAP@0.5 global et par classe de projet/modeles/<nom_poids>.pt sur la partie (test, ou val en essai).

    Le jeu « complet » sert pour tous les poids : val et test sont identiques dans toutes les variantes
    (vérifié par rares/reduction.py et rares/solutions.py), seul l'entraînement change.
    """
    from projet.toles.detecteur import _appareil
    from projet.toles.donnees import preparer_yolo

    modele = tp.charger_yolo(str(config.MODELES / f"{nom_poids}.pt"))
    if list(modele.names.values()) != tp.NEU_CLASSES:
        raise ValueError(f"{nom_poids} n'a pas les classes de NEU-DET.")
    r = modele.val(data=str(preparer_yolo("complet")), split=partie, imgsz=IMGSZ, batch=16, workers=0,
                   device=_appareil(), plots=False, verbose=False, project=str(config.YOLO_RUNS),
                   name=f"{partie}_{nom_poids}", exist_ok=True)
    par_classe = {tp.NEU_CLASSES[int(k)]: float(ap) for k, ap in zip(r.box.ap_class_index, r.box.ap50)}
    return {"map50": float(r.box.map50), "ap50_par_classe": par_classe}


def _tableau_map(series: dict) -> list:
    """series = {nom : [résultats de _map par graine]} -> lignes moyenne ± écart-type, global et par classe."""
    lignes = []
    for mesure in ["mAP@0.5"] + tp.NEU_CLASSES:
        ligne = {"mesure": mesure}
        for nom, res in series.items():
            v = [r["map50"] if mesure == "mAP@0.5" else r["ap50_par_classe"].get(mesure, float("nan")) for r in res]
            ligne[nom] = _moy(v)
        lignes.append(ligne)
    return lignes


# ==========================================================================
# 1. Tôles
# ==========================================================================
def toles(partie: str) -> dict:
    from projet.toles.donnees import preparer_yolo

    print(f"1. Détection, mAP@0.5 sur {partie} des 3 graines de YOLO :")
    detection = {nom: _map(nom, partie) for nom in MODELES_YOLO}
    lignes = _tableau_map({"YOLO (3 graines)": list(detection.values())})
    print(pd.DataFrame(lignes).to_string(index=False))
    _csv("toles_detection", lignes, partie)

    sortie = {"detection": detection}
    try:
        from projet.toles import evaluation
        evaluer = evaluation.evaluer_test
    except (ImportError, AttributeError):
        print("\n2. Coûts : toles/evaluation.py n'est pas encore fusionné (PR #40), partie sautée.")
        return sortie

    print(f"\n2. Coûts par tôle sur {partie}, seuils de la validation (toles_evaluation.json), rien n'est réglé :")
    images = tp.lister_images(preparer_yolo("complet").parent, partie)
    r = evaluer(images, hybride=True)
    lignes = []
    for systeme in ("yolo", "hybride"):
        couts = [v["cout"] for v in r[systeme].values()]
        lignes.append({"système": systeme + (" (recommandé)" if systeme == SYSTEME_RECOMMANDE else ""),
                       "coût par tôle (€)": _moy([c["cout_par_tole"] for c in couts]),
                       "tôles manquées": _moy([c["toles_manquees"] for c in couts]),
                       "confusions": _moy([c["confusions"] for c in couts]),
                       "fausses zones": _moy([c["fausses_zones"] for c in couts])})
    c = r["reference"]["cout"]
    lignes.append({"système": "référence (SVM + localisation classique)", "coût par tôle (€)": f"{c['cout_par_tole']:.3f}",
                   "tôles manquées": c["toles_manquees"], "confusions": c["confusions"],
                   "fausses zones": c["fausses_zones"]})
    print(pd.DataFrame(lignes).to_string(index=False))
    print(f"  ({len(images)} tôles ; YOLO et hybride : moyenne ± écart-type sur les 3 graines)")
    _csv("toles_couts", lignes, partie)

    print(f"\n3. Classification par tôle sur {partie} (classe de l'image) :")
    acc_yolo = [v["classification"]["accuracy"] for v in r["yolo"].values()]
    svm = r["reference"]["classification_svm"]
    lignes = [{"classe": "accuracy", "SVM": f"{svm['accuracy']:.3f}", "YOLO (3 graines)": _moy(acc_yolo)}]
    for k in tp.NEU_CLASSES:
        lignes.append({"classe": f"rappel {k}", "SVM": f"{svm['rappel_par_classe'][k]:.3f}",
                       "YOLO (3 graines)": _moy([v["classification"]["rappel_par_classe"][k]
                                                 for v in r["yolo"].values()])})
    print(pd.DataFrame(lignes).to_string(index=False))
    _csv("toles_classification", lignes, partie)
    return sortie | {"couts": r}


# ==========================================================================
# 2. Défauts rares
# ==========================================================================
def rares(partie: str) -> dict:
    from projet.rares.reduction import CLASSE_RARE, GRAINES, nom_variante
    from projet.rares.solutions import SOLUTIONS
    from projet.toles.detecteur import ESSAIS_PAR_GRAINE

    if list(ESSAIS_PAR_GRAINE) != list(GRAINES):
        raise ValueError("Les graines du complet et du réduit diffèrent.")
    conditions = {"complet": [MODELES_YOLO[i] for i in range(len(GRAINES))]}
    for s in ("base",) + SOLUTIONS:
        noms = [nom_variante(g, s) for g in GRAINES]
        if all((config.MODELES / f"{n}.pt").exists() for n in noms):
            conditions[s] = noms
        elif partie == "test":
            # Une condition ajoutée après la première lecture changerait les résultats enregistrés : tout doit être
            # entraîné avant d'ouvrir le test.
            raise ValueError(f"{s} : poids absents de projet/modeles/. Tout entraîner avant d'ouvrir le test.")
        else:
            print(f"  {s} : poids absents de projet/modeles/, condition sautée.")
    recommandee = SOLUTION_RARE_RETENUE
    if recommandee not in SOLUTIONS:
        raise ValueError(f"SOLUTION_RARE_RETENUE = {recommandee!r} n'est pas une solution de rares/solutions.py.")
    print(f"AP@0.5 sur {partie}, 3 graines par condition. Solution retenue sur la validation (journal, note (a)) : "
          f"{recommandee}")

    mesures = {c: [_map(n, partie) for n in noms] for c, noms in conditions.items()}
    print(pd.DataFrame(_tableau_map(mesures)).to_string(index=False))
    _csv("rares_ap", _tableau_map(mesures), partie)

    # Part de la perte regagnée, graine par graine : (solution - réduit) / (complet - réduit) sur la classe rare.
    ap = {c: [r["ap50_par_classe"][CLASSE_RARE] for r in res] for c, res in mesures.items()}
    lignes = []
    if "base" in ap:
        perte = [a - b for a, b in zip(ap["complet"], ap["base"])]
        print(f"\n{CLASSE_RARE} : perte sans solution (complet - réduit) = {_moy(perte)}")
        for s in SOLUTIONS:
            if s in ap:
                # Part regagnée = gain moyen / perte moyenne, comme dans le journal (convention du rapport). Le
                # rapport graine par graine est affiché en complément : il varie plus quand la perte est petite.
                gain = [x - b for x, b in zip(ap[s], ap["base"])]
                part = [g / p if p else float("nan") for g, p in zip(gain, perte)]
                lignes.append({"solution": s + (" (retenue)" if s == recommandee else ""),
                               f"AP {CLASSE_RARE}": _moy(ap[s]),
                               "part regagnée (gain moyen / perte moyenne)":
                                   f"{statistics.mean(gain) / statistics.mean(perte):.1%}",
                               "part par graine (complément)": _moy(part)})
        if lignes:
            print(pd.DataFrame(lignes).to_string(index=False))
            _csv("rares_perte_regagnee", lignes, partie)
    return {"ap": mesures, "recommandee": recommandee, "perte_regagnee": lignes,
            "classification": classification_rares(partie)}


def classification_rares(partie: str) -> dict:
    """Référence sans deep learning des défauts rares (#11) : tri par tôle, SVM contre YOLO.

    SVM complet, réduit (15 images de la classe rare) et solution retenue sur la validation (rares_svm.json) ;
    YOLO complet, réduit et SOLUTION_RARE_RETENUE ; 3 graines chacun. Les SVM sont réentraînés sur l'entraînement
    seul (déterministe) et leurs descripteurs recalculés depuis les images : rien n'est réglé sur la partie lue.
    """
    from projet.rares import reference_svm as ref_rares
    from projet.rares.reduction import CLASSE_RARE
    from projet.toles.donnees import preparer_yolo

    if ref_rares.SOLUTION_YOLO != SOLUTION_RARE_RETENUE:
        raise ValueError(f"rares/reference_svm.py compare YOLO {ref_rares.SOLUTION_YOLO!r}, test_final retient "
                         f"{SOLUTION_RARE_RETENUE!r} : les deux doivent être la même solution.")
    images = tp.lister_images(preparer_yolo("complet").parent, partie)
    r = ref_rares.evaluer_test(images)  # avec_yolo=True : YOLO mesuré sur les mêmes images, même règle par tôle
    colonnes = {"svm": ("complet", "reduit", r["svm_retenue"]), "yolo": ("complet", "reduit", SOLUTION_RARE_RETENUE)}
    lignes = []
    retenue = f"solution (SVM {r['svm_retenue']}, YOLO {SOLUTION_RARE_RETENUE})"
    for i, condition in enumerate(("complet", "réduit (15 images)", retenue)):
        ligne = {"condition": condition}
        for systeme, variantes in colonnes.items():
            res = [g["classification"] for g in r[systeme][variantes[i]]]
            nom = systeme.upper()
            ligne[f"{nom} : rappel {CLASSE_RARE}"] = _moy([c["rappel_par_classe"][CLASSE_RARE] for c in res])
            ligne[f"{nom} : accuracy"] = _moy([c["accuracy"] for c in res])
        lignes.append(ligne)
    print(f"\nTri par tôle (classe de l'image) sur {partie}, 3 graines : rappel {CLASSE_RARE} et accuracy, "
          f"SVM (sans deep learning, solution {r['svm_retenue']}) contre YOLO ({SOLUTION_RARE_RETENUE}) :")
    print(pd.DataFrame(lignes).to_string(index=False))
    _csv("rares_classification", lignes, partie)
    return r


# ==========================================================================
# 3. Pompes
# ==========================================================================
def pompes(partie: str) -> dict:
    from projet.pompes import donnees, evaluation

    nom, bilan, tableau = evaluation.appliquer(donnees.decouper(avec_test=(partie == "test")), partie)
    print(f"Modèle retenu sur la validation : {nom}, choix (seuil, k) appliqué tel quel à {partie} :")
    evaluation.afficher_choix(nom, bilan)
    print(tableau.to_string(index=False))
    _csv("pompes", tableau.to_dict("records"), partie)
    return {"modele": nom, "bilan": bilan}


# ==========================================================================
def _commit() -> str:
    """Hash du commit lancé (et « +modifs » si des fichiers suivis ont changé) : trace de ce qui a lu le test."""
    try:
        git = ["git", "-C", str(config.RACINE)]
        h = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        sale = subprocess.run(git + ["status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip()
        return h + (" +modifs" if sale else "")
    except (OSError, subprocess.CalledProcessError):
        return "inconnu (pas de dépôt Git)"


def _comparer(nouveau: dict, ancien: dict, chemin="") -> list:
    """Écarts entre deux résultats (nombres à 1e-6 près) : une relance doit redonner la première lecture."""
    if isinstance(nouveau, dict) and isinstance(ancien, dict):
        return [e for k in set(nouveau) | set(ancien)
                for e in _comparer(nouveau.get(k), ancien.get(k), f"{chemin}/{k}")]
    if isinstance(nouveau, (int, float)) and isinstance(ancien, (int, float)):
        return [] if abs(nouveau - ancien) <= 1e-6 else [f"{chemin} : {ancien} -> {nouveau}"]
    if isinstance(nouveau, (list, tuple)) and isinstance(ancien, (list, tuple)) and len(nouveau) == len(ancien):
        return [e for i, (a, b) in enumerate(zip(nouveau, ancien)) for e in _comparer(a, b, f"{chemin}[{i}]")]
    return [] if nouveau == ancien else [f"{chemin} : {ancien} -> {nouveau}"]


def main(etapes=("toles", "rares", "pompes"), partie: str = "test") -> dict:
    if partie not in ("test", "val"):
        raise ValueError(partie)
    print(f"Configuration pré-enregistrée : YOLO {list(MODELES_YOLO)} à {IMGSZ} px ; système recommandé "
          f"{SYSTEME_RECOMMANDE} ; défauts rares : {SOLUTION_RARE_RETENUE} ; pompes : choix de "
          "pompes_evaluation.json.")
    if partie == "test" and not TEST_OUVERT:
        print("Test pas encore ouvert (TEST_OUVERT = False dans projet/test_final.py) : rien n'est lu.")
        return {}
    if partie == "val":
        print("ESSAI SUR LA VALIDATION : vérifie le code, les chiffres ne sont pas ceux du test.")

    fonctions = {"toles": toles, "rares": rares, "pompes": pompes}
    resultats = {}
    for nom in etapes:
        debut = time.time()
        print(f"\n--- {nom} ({partie}) ---")
        resultats[nom] = fonctions[nom](partie)
        print(f"  ({time.time() - debut:.0f} s)")

    if partie == "test":
        resultats = json.loads(json.dumps(resultats, default=str))  # même forme que relu depuis le fichier
        sauve = json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}
        for nom, r in resultats.items():
            if nom not in sauve:
                sauve[nom] = {"premiere_lecture": time.strftime("%Y-%m-%d %H:%M"), "commit": _commit(), "resultats": r}
                print(f"\n{nom} : première lecture du test enregistrée dans {FICHIER.name}.")
            else:
                ecarts = _comparer(r, sauve[nom]["resultats"])
                print(f"\n{nom} : identique à la première lecture du {sauve[nom]['premiere_lecture']}."
                      if not ecarts else f"\n{nom} : ATTENTION, {len(ecarts)} écart(s) avec la première lecture : "
                                         + " ; ".join(ecarts[:5]))
        FICHIER.write_text(json.dumps(sauve, indent=1, ensure_ascii=False), encoding="utf-8")
    return resultats


if __name__ == "__main__":
    main(partie="val" if "--essai-sur-val" in sys.argv else "test")
