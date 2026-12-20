"""Évaluation des tôles par les coûts : seuil de YOLO au coût minimal (validation), référence au même barème.

Coût par tôle (NEU-DET n'a aucune tôle saine, donc pas de fausse alerte « par tôle ») :
- aucune boîte gardée : défaut livré -> cout_defaut
- meilleure boîte de la mauvaise classe : mauvais traitement -> cout_confusion
- chaque boîte sans défaut réel dessous (IoU < 0.5) : zone réinspectée pour rien -> cout_fausse_alerte
Limite : les fausses alertes sur tôles saines ne sont pas mesurées.

On ne passe pas par couts.seuil_cout_minimal car il ne gère que FN / FP, pas la confusion.
Le test n'est lu que via evaluer_test, appelée par test_final.py.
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

# 3 graines pour avoir moyenne ± écart-type
MODELES_YOLO = ("yolo_complet", "yolo_complet_g1", "yolo_complet_g2")
SEUIL_IOU = 0.5
FICHIER_EVALUATION = config.CACHE / "toles_evaluation.json"  # seuils choisis sur la validation
AUCUNE = -1  # tôle sans aucune boîte


# ==========================================================================
# 1. Vérités et prédictions
# ==========================================================================
def classe_image(image) -> int:
    """crazing_12.jpg -> crazing (même étiquette que le SVM)."""
    return next(i for i, c in enumerate(tp.NEU_CLASSES) if Path(image).stem.startswith(c))


def verites(images) -> list:
    """Par image : (boîtes vraies, classe de la tôle, types présents)."""
    sortie = []
    for im in images:
        boites, classes = tp.lire_annotations(im)
        classe, presents = classe_image(im), set(classes.tolist())
        # le type du nom de fichier doit être annoté sur l'image
        if classe not in presents:
            raise ValueError(f"{im} : aucune boîte {tp.NEU_CLASSES[classe]}, types annotés {sorted(presents)}.")
        sortie.append((boites, classe, presents))
    return sortie


def predire_yolo(nom: str, images) -> list:
    """(boîtes, scores, classes) par image, conf 0.01 : le vrai seuil est choisi après.
    NMS agnostique sinon 2 boîtes de classes différentes au même endroit = une fausse zone en trop."""
    modele = tp.charger_yolo(str(config.MODELES / f"{nom}.pt"))
    return tp.predictions_yolo(modele, images, conf=0.01, taille=416, agnostique=True)


def predire_reference(images) -> tuple:
    """Référence au format YOLO + classes SVM. Pas de score donc tout à 1.0 (un seul seuil possible)."""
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
    """Boîte prédite sur un vrai défaut (IoU >= 0.5) ? Pas d'appariement 1 à 1 comme pour le F1 : deux boîtes
    sur le même défaut, l'opérateur regarde quand même la même zone."""
    return np.array([any(reference_svm.iou(p, v) >= SEUIL_IOU for v in boites_vraies) for p in boites_pred],
                    dtype=bool)


def _issues(predictions, vrais, seuil: float) -> dict:
    """Manquées, confondues, fausses zones au seuil donné."""
    manquees, confusions, tout_type, fausses_zones = 0, 0, 0, 0
    for (b, s, c), (bv, classe, presents) in zip(predictions, vrais):
        garde = s >= seuil
        if not garde.any():
            manquees += 1
            continue
        meilleure = c[garde][np.argmax(s[garde])]
        confusions += int(meilleure != classe)
        tout_type += int(meilleure not in presents)  # juste affiché, pas utilisé pour le seuil
        fausses_zones += int((~_recouvre(b[garde], bv)).sum())
    return {"toles_manquees": manquees, "confusions": confusions, "fausses_zones": fausses_zones,
            "confusions_tout_type": tout_type}


def _chiffrer(issues: dict, n_toles: int, cout_defaut, cout_fausse_alerte, cout_confusion) -> dict:
    total = (cout_defaut * issues["toles_manquees"] + cout_confusion * issues["confusions"]
             + cout_fausse_alerte * issues["fausses_zones"])
    return issues | {"cout_total": float(total), "cout_par_tole": float(total / n_toles), "n_toles": n_toles}


def cout_toles(predictions, images, cout_defaut, cout_fausse_alerte, cout_confusion, seuil: float = 0.0) -> dict:
    """Coût total (€) et détail au seuil donné."""
    vrais = verites(images)
    return _chiffrer(_issues(predictions, vrais, seuil), len(vrais), cout_defaut, cout_fausse_alerte,
                     cout_confusion)


# ==========================================================================
# 3. Seuil au coût minimal (validation)
# ==========================================================================
def seuil_cout_minimal(predictions, images, cout_defaut, cout_fausse_alerte, cout_confusion) -> dict:
    """Teste chaque score observé comme seuil (+inf = rien signaler), garde le coût min.
    Entre deux scores rien ne change donc ça suffit. En cas d'égalité on prend le seuil le plus bas
    (plus de boîtes, moins de défauts livrés)."""
    vrais = verites(images)
    candidats = np.unique(np.concatenate([s for _, s, _ in predictions] + [[np.inf]]))
    # ne dépend pas du seuil, on le calcule une fois
    recouvre = [_recouvre(b, bv) for (b, _, _), (bv, _, _) in zip(predictions, vrais)]
    meilleur = None
    for seuil in candidats:  # ordre croissant -> premier min = seuil le plus bas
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
    # on recompte avec _issues pour vérifier qu'on retombe sur le même coût
    final = _chiffrer(_issues(predictions, vrais, meilleur["seuil"]), len(vrais), cout_defaut, cout_fausse_alerte,
                      cout_confusion)
    if final["cout_total"] != meilleur["cout_total"]:
        raise ValueError(f"Balayage ({meilleur['cout_total']}) et recomptage ({final['cout_total']}) divergent.")
    return final | {"seuil": meilleur["seuil"], "n_seuils_essayes": len(candidats)}


# ==========================================================================
# 4. Classification par tôle
# ==========================================================================
def classes_par_tole(predictions) -> np.ndarray:
    """Classe de la boîte au meilleur score (AUCUNE si pas de boîte)."""
    return np.array([int(c[np.argmax(s)]) if len(s) else AUCUNE for _, s, c in predictions])


def classification(vrais, y_pred) -> dict:
    """Accuracy, rappel par classe, matrice (dernière colonne = aucune boîte)."""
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
# Ajouté après avoir vu la validation (SVM 0.992 vs YOLO 0.969 en classification), pas de nouvel entraînement.
def predictions_hybrides(predictions, classes_svm) -> list:
    """Boîtes et scores de YOLO, classe donnée par le SVM."""
    return [(b, s, np.full(len(s), int(k))) for (b, s, _), k in zip(predictions, classes_svm)]


# ==========================================================================
# 6. Sensibilité aux coûts : on change un coût à la fois
# ==========================================================================
FAUSSES_ZONES_ESSAYEES = (2, 5, 20)
DEFAUTS_ESSAYES = (200, 2000)


def _classement(couts_systemes: dict) -> list:
    return sorted(couts_systemes, key=couts_systemes.get)


def sensibilite(preds_yolo: dict, preds_ref, classes_svm, images, cout_defaut, cout_fausse_alerte,
                cout_confusion) -> list:
    """Rechoisit les seuils pour chaque jeu de coûts et classe les 3 systèmes : est-ce que la conclusion
    tient si nos coûts sont faux d'un facteur 2 à 4 ?"""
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
    """Seuils YOLO et hybride sur la validation, coût de la référence, sensibilité, sauvegarde JSON."""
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
    """Applique les seuils de la validation aux images de test, sans rien régler.
    Les coûts doivent être les mêmes que ceux du réglage (vérifié)."""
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
    debut = time.time()
    afficher(evaluer_validation(config.TOLES_COUT_DEFAUT_LIVRE, config.TOLES_COUT_FAUSSE_ALERTE,
                                config.TOLES_COUT_CONFUSION))
    print(f"\nDurée totale : {time.time() - debut:.0f} s ; seuils sauvegardés dans {FICHIER_EVALUATION.name}")
