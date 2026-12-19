"""Évaluation des tôles par les coûts : seuil de YOLO au coût minimal, référence au même barème, tri par tôle.

Modélisation du coût (NEU-DET ne contient AUCUNE tôle saine : chaque image a au moins un défaut, donc une fausse
alerte « par tôle » n'existe pas dans nos données). Pour chaque tôle, avec les boîtes gardées au seuil :
- aucune boîte : la tôle passe, le défaut est livré -> cout_defaut ;
- au moins une boîte, mais la boîte au score le plus haut n'a pas la classe de la tôle : la tôle est écartée mais
  orientée vers le mauvais traitement -> cout_confusion ;
- chaque boîte qui ne recouvre aucun défaut réel (IoU < 0.5 avec toutes les boîtes vraies, quelle que soit leur
  classe) : une zone réinspectée pour rien -> cout_fausse_alerte.
Limite majeure : on ne mesure pas les fausses alertes sur des tôles saines, que la ligne verra pourtant en majorité.

Classe d'une tôle : celle de l'image (nom du fichier), la même étiquette que pour le SVM. Ce n'est pas toujours le
seul type présent : 7 tôles de validation sur 120 (73 sur 1080 en entraînement) portent aussi des boîtes d'un autre
type (souvent inclusion). On affiche donc en complément la règle « tout type présent » (pas de confusion si la
classe de la meilleure boîte est annotée quelque part sur la tôle), sans l'utiliser pour choisir le seuil.

Pourquoi le balayage du seuil est fait ici et non avec couts.seuil_cout_minimal : celui-ci ne connaît que deux
erreurs binaires (FN, FP) par exemple. Ici une tôle a trois issues (manquée, confondue, bien triée) plus un nombre
de fausses zones : c'est ce qui permet d'utiliser le coût de confusion. Le principe est le même : on essaie tous
les scores observés comme seuils, sur la VALIDATION seulement.

Ce module ne lit jamais le test : evaluer_test(images_test) applique les seuils déjà choisis aux images que
test_final.py lui passe, sans rien régler.
"""
import json
import statistics
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles import reference_svm
from projet.toles.donnees import preparer_yolo

# Modèles YOLO évalués : le retenu (graine 0) et ses deux répétitions, pour donner moyenne ± écart-type.
MODELES_YOLO = ("yolo_complet", "yolo_complet_g1", "yolo_complet_g2")
SEUIL_IOU = 0.5
# Seuils retenus sur la validation et résultats de validation. Chemin défini ici et non dans config.py pour ne
# pas entrer en conflit avec la PR des coûts (#38) ; à y déplacer ensuite si on veut.
FICHIER_EVALUATION = config.CACHE / "toles_evaluation.json"
AUCUNE = -1  # « classe » d'une tôle sur laquelle le détecteur ne met aucune boîte


# ==========================================================================
# 1. Vérités et prédictions
# ==========================================================================
def classe_image(image) -> int:
    """Classe d'une tôle : celle du nom de l'image (crazing_12.jpg -> crazing), comme pour le SVM."""
    return next(i for i, c in enumerate(tp.NEU_CLASSES) if Path(image).stem.startswith(c))


def verites(images) -> list:
    """Par image : (boîtes vraies (n, 4), classe de la tôle, types présents). Annotations du jeu YOLO (labels/)."""
    sortie = []
    for im in images:
        boites, classes = tp.lire_annotations(im)
        classe, presents = classe_image(im), set(classes.tolist())
        # Garde-fou : le type qui donne son nom à l'image doit être annoté dessus, sinon l'étiquette est douteuse.
        if classe not in presents:
            raise ValueError(f"{im} : aucune boîte {tp.NEU_CLASSES[classe]}, types annotés {sorted(presents)}.")
        sortie.append((boites, classe, presents))
    return sortie


def predire_yolo(nom: str, images) -> list:
    """Par image : (boîtes (n, 4), scores (n,), classes (n,)) de projet/modeles/<nom>.pt, dès conf 0.01.

    Le seuil est appliqué ensuite (balayage). NMS agnostique, comme dans reference_svm : deux boîtes de classes
    différentes sur la même zone compteraient sinon une fausse zone de trop. Les tôles à plusieurs types (6 %)
    n'en souffrent pas tant que leurs défauts ne se recouvrent pas.
    """
    modele = tp.charger_yolo(str(config.MODELES / f"{nom}.pt"))
    return tp.predictions_yolo(modele, images, conf=0.01, taille=416, agnostique=True)


def predire_reference(images) -> tuple:
    """Référence sans deep learning : (prédictions au même format que YOLO, classes du SVM par tôle).

    Toutes ses boîtes ont le score 1.0 (elle n'a pas de score) : un seul point de fonctionnement.
    """
    modele = reference_svm.entrainer_retenue()
    classes = reference_svm.predire_classes(modele, images)
    sortie = []
    for boites_image in reference_svm.localiser(images, classes):
        b = np.array([p[0] for p in boites_image], dtype=np.float32).reshape(-1, 4)
        sortie.append((b, np.ones(len(b)), np.array([p[2] for p in boites_image], dtype=int)))
    return sortie, classes


# ==========================================================================
# 2. Coût d'un jeu de prédictions
# ==========================================================================
def _recouvre(boites_pred, boites_vraies) -> np.ndarray:
    """Pour chaque boîte prédite : recouvre-t-elle un défaut réel (IoU >= 0.5 avec au moins une boîte vraie) ?

    Pas d'appariement un à un ici (contrairement au F1) : deux boîtes sur le même défaut ne coûtent pas une zone
    réinspectée pour rien, l'opérateur regarde la même zone.
    """
    return np.array([any(reference_svm.iou(p, v) >= SEUIL_IOU for v in boites_vraies) for p in boites_pred],
                    dtype=bool)


def _issues(predictions, vrais, seuil: float) -> dict:
    """Comptes par tôle au seuil donné : manquées, confondues, fausses zones (et confusions « tout type »)."""
    manquees, confusions, tout_type, fausses_zones = 0, 0, 0, 0
    for (b, s, c), (bv, classe, presents) in zip(predictions, vrais):
        garde = s >= seuil
        if not garde.any():
            manquees += 1
            continue
        meilleure = c[garde][np.argmax(s[garde])]
        confusions += int(meilleure != classe)
        tout_type += int(meilleure not in presents)  # complément, jamais utilisé pour le seuil
        fausses_zones += int((~_recouvre(b[garde], bv)).sum())
    return {"toles_manquees": manquees, "confusions": confusions, "fausses_zones": fausses_zones,
            "confusions_tout_type": tout_type}


def _chiffrer(issues: dict, n_toles: int, cout_defaut, cout_fausse_alerte, cout_confusion) -> dict:
    total = (cout_defaut * issues["toles_manquees"] + cout_confusion * issues["confusions"]
             + cout_fausse_alerte * issues["fausses_zones"])
    return issues | {"cout_total": float(total), "cout_par_tole": float(total / n_toles), "n_toles": n_toles}


def cout_toles(predictions, images, cout_defaut, cout_fausse_alerte, cout_confusion, seuil: float = 0.0) -> dict:
    """Coût total (€) et détail pour des prédictions [(boîtes, scores, classes)] par image, au seuil donné."""
    vrais = verites(images)
    return _chiffrer(_issues(predictions, vrais, seuil), len(vrais), cout_defaut, cout_fausse_alerte,
                     cout_confusion)


# ==========================================================================
# 3. Seuil au coût minimal (validation)
# ==========================================================================
def seuil_cout_minimal(predictions, images, cout_defaut, cout_fausse_alerte, cout_confusion) -> dict:
    """Essaie comme seuil chaque score observé (plus +inf : ne rien signaler) et garde le coût minimal.

    Entre deux scores observés, les boîtes gardées ne changent pas : aucun autre seuil ne peut faire mieux.
    À égalité de coût, on garde le seuil le plus BAS : il garde plus de boîtes, donc protège mieux contre le
    défaut livré, l'erreur la plus chère (règle fixée avant de regarder les résultats).
    """
    vrais = verites(images)
    candidats = np.unique(np.concatenate([s for _, s, _ in predictions] + [[np.inf]]))
    # Le recouvrement d'une boîte ne dépend pas du seuil : calculé une fois, puis chaque seuil ne fait que compter.
    recouvre = [_recouvre(b, bv) for (b, _, _), (bv, _, _) in zip(predictions, vrais)]
    meilleur = None
    for seuil in candidats:  # croissants : le premier minimum strict est le seuil le plus bas
        manquees = confusions = fausses = 0
        for (b, s, c), (_, classe, _), rec in zip(predictions, vrais, recouvre):
            garde = s >= seuil
            if not garde.any():
                manquees += 1
                continue
            confusions += int(c[garde][np.argmax(s[garde])] != classe)
            fausses += int((~rec[garde]).sum())
        r = _chiffrer({"toles_manquees": manquees, "confusions": confusions, "fausses_zones": fausses},
                      len(vrais), cout_defaut, cout_fausse_alerte, cout_confusion)
        if meilleur is None or r["cout_total"] < meilleur["cout_total"]:
            meilleur = r | {"seuil": float(seuil)}
    # Recompté au seuil retenu avec _issues, qui ajoute le complément « tout type présent » ; les deux calculs
    # doivent donner le même coût (garde-fou contre une divergence entre le balayage et cout_toles).
    final = _chiffrer(_issues(predictions, vrais, meilleur["seuil"]), len(vrais), cout_defaut, cout_fausse_alerte,
                      cout_confusion)
    if final["cout_total"] != meilleur["cout_total"]:
        raise ValueError(f"Balayage ({meilleur['cout_total']}) et recomptage ({final['cout_total']}) divergent.")
    return final | {"seuil": meilleur["seuil"], "n_seuils_essayes": len(candidats)}


# ==========================================================================
# 4. Classification par tôle
# ==========================================================================
def classes_par_tole(predictions) -> np.ndarray:
    """Classe d'une tôle selon un détecteur : celle de sa boîte au score le plus haut (AUCUNE s'il n'en a pas)."""
    return np.array([int(c[np.argmax(s)]) if len(s) else AUCUNE for _, s, c in predictions])


def classification(vrais, y_pred) -> dict:
    """Accuracy, rappel par classe et matrice de confusion (colonne en plus : aucune boîte), par rapport à la
    classe de l'image ; plus l'accuracy « tout type présent » en complément."""
    y_vrai, y_pred = np.array([classe for _, classe, _ in vrais]), np.asarray(y_pred)
    etiquettes = list(range(len(tp.NEU_CLASSES))) + [AUCUNE]
    mc = confusion_matrix(y_vrai, y_pred, labels=etiquettes)[: len(tp.NEU_CLASSES)]
    return {"accuracy": float(np.mean(y_vrai == y_pred)),
            "accuracy_tout_type": float(np.mean([p in pr for p, (_, _, pr) in zip(y_pred.tolist(), vrais)])),
            "rappel_par_classe": {c: float(mc[i, i] / mc[i].sum()) for i, c in enumerate(tp.NEU_CLASSES)},
            "matrice": mc.tolist()}


def afficher_matrice(nom: str, resultat: dict) -> None:
    print(f"  {nom} (lignes : vraie classe ; colonnes : prédite, même ordre, puis « aucune boîte »)")
    for classe, ligne in zip(tp.NEU_CLASSES, resultat["matrice"]):
        print(f"    {classe:<16} " + " ".join(f"{v:3d}" for v in ligne))


# ==========================================================================
# 5. Système hybride : boîtes de YOLO, type de la tôle donné par le SVM
# ==========================================================================
# Ajouté APRÈS avoir vu la validation (le SVM nomme mieux le défaut que YOLO : 0.992 contre 0.969). Aucun
# entraînement : on réutilise les deux modèles retenus. Son seuil est rechoisi au coût minimal sur la validation ;
# la configuration doit être figée dans test_final.py avant le test.
def predictions_hybrides(predictions, classes_svm) -> list:
    """Mêmes boîtes et scores que YOLO, mais toutes les boîtes d'une tôle prennent la classe prédite par le SVM."""
    return [(b, s, np.full(len(s), int(k))) for (b, s, _), k in zip(predictions, classes_svm)]


# ==========================================================================
# 6. Sensibilité aux coûts (comme pompes/evaluation.py) : un coût change, les autres restent ceux du barème
# ==========================================================================
FAUSSES_ZONES_ESSAYEES = (2, 5, 20)   # € par zone réinspectée pour rien, défaut livré au barème
DEFAUTS_ESSAYES = (200, 2000)         # € par tôle défectueuse livrée, fausse zone au barème


def _classement(couts_systemes: dict) -> list:
    return sorted(couts_systemes, key=couts_systemes.get)


def sensibilite(preds_yolo: dict, preds_ref, classes_svm, images, cout_defaut, cout_fausse_alerte,
                cout_confusion) -> list:
    """Pour chaque jeu de coûts : seuils rechoisis sur la validation, coûts, et classement des trois systèmes.

    Le classement compare le coût moyen des 3 graines de YOLO et de l'hybride au coût de la référence. Il sert à
    savoir si la conclusion tient quand nos hypothèses de coût sont fausses d'un facteur 2 à 4.
    """
    cas = [(cout_defaut, fa, cout_confusion) for fa in FAUSSES_ZONES_ESSAYEES]
    cas += [(d, cout_fausse_alerte, cout_confusion) for d in DEFAUTS_ESSAYES]
    sortie = []
    for couts in cas:
        yolo = [seuil_cout_minimal(p, images, *couts) for p in preds_yolo.values()]
        hybride = [seuil_cout_minimal(predictions_hybrides(p, classes_svm), images, *couts)
                   for p in preds_yolo.values()]
        ref = cout_toles(preds_ref, images, *couts, seuil=1.0)
        systemes = {"YOLO": statistics.mean(r["cout_total"] for r in yolo),
                    "hybride": statistics.mean(r["cout_total"] for r in hybride), "référence": ref["cout_total"]}
        sortie.append({"couts": couts, "seuils_yolo": [r["seuil"] for r in yolo],
                       "seuils_hybride": [r["seuil"] for r in hybride], "cout_moyen": systemes,
                       "manquees_yolo": [r["toles_manquees"] for r in yolo], "classement": _classement(systemes)})
    return sortie


# ==========================================================================
# 7. Validation complète, sauvegarde, application au test
# ==========================================================================
def images_val() -> list:
    return tp.lister_images(preparer_yolo("complet").parent, "val")


def evaluer_validation(cout_defaut, cout_fausse_alerte, cout_confusion) -> dict:
    """Règle le seuil de chaque YOLO et de chaque hybride sur la validation, chiffre la référence, étudie la
    sensibilité aux coûts, et sauvegarde le tout."""
    images = images_val()
    vrais = verites(images)
    couts = (cout_defaut, cout_fausse_alerte, cout_confusion)
    resultats = {"couts": dict(zip(("defaut_livre", "fausse_alerte", "confusion"), couts)),
                 "n_images_val": len(images), "yolo": {}, "hybride": {}}
    preds_ref, classes_svm = predire_reference(images)
    preds_yolo = {}
    for nom in MODELES_YOLO:
        preds_yolo[nom] = predire_yolo(nom, images)
        resultats["yolo"][nom] = {"seuil": seuil_cout_minimal(preds_yolo[nom], images, *couts),
                                  "classification": classification(vrais, classes_par_tole(preds_yolo[nom]))}
        resultats["hybride"][nom] = {"seuil": seuil_cout_minimal(predictions_hybrides(preds_yolo[nom], classes_svm),
                                                                 images, *couts)}
    resultats["reference"] = {"cout": cout_toles(preds_ref, images, *couts, seuil=1.0),
                              "classification_svm": classification(vrais, classes_svm)}
    resultats["toles_plusieurs_types"] = [Path(im).stem for im, (_, _, pr) in zip(images, vrais) if len(pr) > 1]
    resultats["sensibilite"] = sensibilite(preds_yolo, preds_ref, classes_svm, images, *couts)
    FICHIER_EVALUATION.write_text(json.dumps(resultats, indent=1), encoding="utf-8")
    return resultats


def _moy(valeurs) -> str:
    return f"{statistics.mean(valeurs):.3f} ± {statistics.stdev(valeurs):.3f}"


def afficher(resultats: dict) -> None:
    n = resultats["n_images_val"]
    c = resultats["couts"]
    print(f"Coûts : défaut livré {c['defaut_livre']} €, fausse zone {c['fausse_alerte']} €, confusion "
          f"{c['confusion']} € ; validation : {n} tôles")
    print(f"\n  {'Modèle':<18} {'seuil':>7} {'coût €':>8} {'€/tôle':>7} {'manquées':>9} {'confus.':>8} "
          f"{'fausses zones':>14}")
    lignes = [(nom, r["seuil"]) for nom, r in resultats["yolo"].items()]
    lignes += [(f"hybride {nom[5:]}", r["seuil"]) for nom, r in resultats["hybride"].items()]
    lignes.append(("référence (SVM)", resultats["reference"]["cout"] | {"seuil": None}))
    for nom, r in lignes:
        seuil = "—" if r["seuil"] is None else f"{r['seuil']:.3f}"
        print(f"  {nom:<18} {seuil:>7} {r['cout_total']:8.0f} {r['cout_par_tole']:7.2f} "
              f"{r['toles_manquees']:9d} {r['confusions']:8d} {r['fausses_zones']:14d}")
    y = [r["seuil"] for r in resultats["yolo"].values()]
    print(f"  {'YOLO, 3 graines':<18} {'':>7} {_moy([r['cout_total'] for r in y]):>8}  €/tôle "
          f"{_moy([r['cout_par_tole'] for r in y])} ; manquées {_moy([r['toles_manquees'] for r in y])} ; "
          f"confusions {_moy([r['confusions'] for r in y])} ; fausses zones {_moy([r['fausses_zones'] for r in y])}")
    h = [r["seuil"] for r in resultats["hybride"].values()]
    print(f"  {'hybride, 3 graines':<18} {'':>7} {_moy([r['cout_total'] for r in h]):>8}  €/tôle "
          f"{_moy([r['cout_par_tole'] for r in h])} ; manquées {_moy([r['toles_manquees'] for r in h])} ; "
          f"confusions {_moy([r['confusions'] for r in h])} ; fausses zones {_moy([r['fausses_zones'] for r in h])}")
    print("  (hybride : boîtes et seuil de YOLO, type de la tôle par le SVM ; configuration ajoutée après avoir vu "
          "la validation)")

    print("\nSensibilité aux coûts (seuils rechoisis à chaque fois ; coût moyen des 3 graines pour YOLO et l'hybride) :")
    for cas in resultats["sensibilite"]:
        d, fa, cf = cas["couts"]
        classement = " < ".join(cas["classement"])
        print(f"  défaut {d:>4} €, fausse zone {fa:>2} €, confusion {cf} € : seuils YOLO "
              + " / ".join(f"{x:.3f}" for x in cas["seuils_yolo"]) + " ; hybride "
              + " / ".join(f"{x:.3f}" for x in cas["seuils_hybride"])
              + f" ; YOLO manquées {cas['manquees_yolo']}")
        print("      coûts moyens : " + ", ".join(f"{k} {v:.0f} €" for k, v in cas["cout_moyen"].items())
              + f" ; classement {classement}")
    reference_cas = next(x["classement"] for x in resultats["sensibilite"] if tuple(x["couts"]) == tuple(c.values()))
    changes = [x["couts"] for x in resultats["sensibilite"] if x["classement"] != reference_cas]
    print(f"  Classement du barème : {' < '.join(reference_cas)} ; "
          + ("il ne change dans aucun cas." if not changes else f"il change pour les coûts {changes}."))

    print("\nClassification par tôle (YOLO : classe de la boîte au score le plus haut) :")
    cls = {nom: r["classification"] for nom, r in resultats["yolo"].items()}
    cls["référence, SVM seul"] = resultats["reference"]["classification_svm"]
    print(f"  {'':<22}" + "".join(f"{c[:9]:>10}" for c in tp.NEU_CLASSES) + f"{'accuracy':>10}")
    for nom, r in cls.items():
        print(f"  {nom:<22}" + "".join(f"{r['rappel_par_classe'][c]:10.3f}" for c in tp.NEU_CLASSES)
              + f"{r['accuracy']:10.3f}")
    print(f"  YOLO, 3 graines : accuracy {_moy([r['accuracy'] for r in list(cls.values())[:3]])}")
    print("\nComplément, règle « tout type présent » (pas de confusion si la classe prédite est annotée sur la "
          "tôle ; non utilisée pour le seuil) :")
    for nom, r in resultats["yolo"].items():
        print(f"  {nom:<22} accuracy {r['classification']['accuracy_tout_type']:.3f} ; au seuil retenu, "
              f"confusions {r['seuil']['confusions_tout_type']} (au lieu de {r['seuil']['confusions']})")
    ref = resultats["reference"]
    print(f"  {'référence, SVM seul':<22} accuracy {ref['classification_svm']['accuracy_tout_type']:.3f} ; "
          f"confusions {ref['cout']['confusions_tout_type']} (au lieu de {ref['cout']['confusions']})")
    print(f"  Tôles de validation à plusieurs types ({len(resultats['toles_plusieurs_types'])}) : "
          + ", ".join(resultats["toles_plusieurs_types"]))
    afficher_matrice("YOLO yolo_complet", cls["yolo_complet"])
    afficher_matrice("Référence, SVM seul", cls["référence, SVM seul"])


def evaluer_test(images_test, cout_defaut=None, cout_fausse_alerte=None, cout_confusion=None,
                 hybride: bool = False) -> dict:
    """Applique aux images que test_final.py lui passe les seuils retenus sur la validation, SANS rien régler.

    Les coûts par défaut viennent de config.py ; ils doivent être ceux avec lesquels les seuils ont été choisis
    (sinon le seuil ne serait plus celui du coût minimal). hybride=True ajoute le système hybride (boîtes de YOLO,
    type par le SVM) à ses seuils de validation : à décider dans test_final.py AVANT de lancer le test.
    """
    sauve = json.loads(FICHIER_EVALUATION.read_text(encoding="utf-8"))
    couts = (config.TOLES_COUT_DEFAUT_LIVRE if cout_defaut is None else cout_defaut,
             config.TOLES_COUT_FAUSSE_ALERTE if cout_fausse_alerte is None else cout_fausse_alerte,
             config.TOLES_COUT_CONFUSION if cout_confusion is None else cout_confusion)
    if list(couts) != list(sauve["couts"].values()):
        raise ValueError(f"Coûts {couts} différents de ceux du réglage {sauve['couts']} : relancer "
                         "`uv run python -m projet.toles.evaluation` sur la validation d'abord.")
    vrais = verites(images_test)
    sortie = {"yolo": {}, "hybride": {}}
    preds_ref, classes_svm = predire_reference(images_test)
    for nom, r in sauve["yolo"].items():
        preds = predire_yolo(nom, images_test)
        sortie["yolo"][nom] = {"seuil": r["seuil"]["seuil"],
                               "cout": cout_toles(preds, images_test, *couts, seuil=r["seuil"]["seuil"]),
                               "classification": classification(vrais, classes_par_tole(preds))}
        if hybride:
            seuil_h = sauve["hybride"][nom]["seuil"]["seuil"]
            sortie["hybride"][nom] = {"seuil": seuil_h, "cout": cout_toles(predictions_hybrides(preds, classes_svm),
                                                                           images_test, *couts, seuil=seuil_h)}
    sortie["reference"] = {"cout": cout_toles(preds_ref, images_test, *couts, seuil=1.0),
                           "classification_svm": classification(vrais, classes_svm)}
    return sortie


if __name__ == "__main__":
    # Ne tourne qu'avec les coûts de config.py (PR #38). Tout est refait sur la validation (YOLO sur CPU).
    debut = time.time()
    afficher(evaluer_validation(config.TOLES_COUT_DEFAUT_LIVRE, config.TOLES_COUT_FAUSSE_ALERTE,
                                config.TOLES_COUT_CONFUSION))
    print(f"\nDurée totale : {time.time() - debut:.0f} s ; seuils sauvegardés dans {FICHIER_EVALUATION.name}")
