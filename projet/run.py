"""Point d'entrée unique : relance tout, des sauvegardes jusqu'aux résultats sur le test.

    uv run python -m projet.run [--etape toles|rares|pompes|tout] [--reentrainer] [--verifier-test]

Chaque étape recharge les poids (projet/modeles/) et les calculs longs (projet/cache/) versionnés, puis vérifie
qu'ils redonnent les chiffres de validation du journal. Rien n'est re-réglé : les choix (hyperparamètres, seuils,
modèle retenu) sont ceux écrits dans le cache. Les résultats vont dans projet/sorties/ (un CSV par étape, et
run.log, copie de tout ce qui s'affiche).

--reentrainer refait ce qui est faisable en une commande : les grilles de la référence des tôles (environ 25 s), les
seuils des tôles au coût minimal (environ 75 s), les prédictions YOLO de la référence des défauts rares (environ
30 à 75 s) et l'autoencodeur des pompes (quelques minutes sur CPU), puis le choix du seuil des pompes. Les
entraînements YOLO (environ 25 min de GPU chacun) se relancent depuis toles/detecteur.py et rares/ : ils sont dans
le code, mais trop longs pour le pipeline.

Le test n'est lu que par test_final.py. Il a été lu une seule fois (première lecture enregistrée, avec sa date et son
commit, dans projet/cache/test_final.json) : par défaut, l'étape test affiche ces résultats enregistrés, sans relire
le test (quelques secondes). --verifier-test relance test_final.py, qui relit le test et vérifie que les chiffres
sont identiques à la première lecture (plusieurs minutes : de 3 à 30 selon la machine).

Une étape qui échoue (par exemple NEU-DET absent de donnees/NEU/) n'empêche pas les suivantes ; la commande se
termine alors avec un code d'erreur.

Propriétaire : P3.
"""
import argparse
import json
import statistics
import sys
import time
import traceback

import pandas as pd

from projet import config  # avant tout le reste : config rend outils/ importable

ETAPES = ("toles", "rares", "pompes")


class Journal:
    """Écrit à l'écran et dans projet/sorties/run.log en même temps."""

    def __init__(self, ecran, fichier):
        self.ecran, self.fichier = ecran, fichier

    def write(self, texte):
        self.ecran.write(texte)
        self.fichier.write(texte)

    def flush(self):
        self.ecran.flush()
        self.fichier.flush()


def ecrire_csv(nom, lignes):
    """projet/sorties/<nom>.csv, à partir d'une liste de dictionnaires (une ligne chacun)."""
    chemin = config.SORTIES / f"{nom}.csv"
    pd.DataFrame(lignes).to_csv(chemin, index=False)
    print(f"  -> {chemin.relative_to(config.RACINE)}")


def moyenne_ecart(valeurs):
    return {"moyenne": round(statistics.mean(valeurs), 4), "ecart_type": round(statistics.stdev(valeurs), 4)}


# ==========================================================================
# Les étapes (chacune appelle les fonctions de son propriétaire)
# ==========================================================================
def etape_toles(reentrainer):
    """P1 : YOLO sur 3 graines (lu dans le cache), puis référence SVM + localisation contre YOLO sur la validation,
    puis les coûts par tôle de YOLO, de l'hybride et de la référence."""
    from projet.toles import detecteur, reference_svm

    synthese = detecteur.synthese_graines()
    ecrire_csv("toles_yolo_graines", [{"mesure": nom, **dict(zip(("moyenne", "ecart_type"), v))}
                                      for nom, v in synthese.items()])
    print()
    # Lit les images de validation de donnees/NEU/ et vérifie que le cache redonne les chiffres du journal.
    reference_svm.main(reregler=reentrainer)
    print()
    couts_toles(reentrainer)


def couts_toles(reentrainer):
    """Seuils au coût minimal de toles/evaluation.py. Sans --reentrainer, ils sont lus dans toles_evaluation.json
    (YOLO n'est pas relancé) ; avec, tout est refait sur la validation (environ 75 s sur CPU)."""
    from projet.toles import evaluation

    couts = {"defaut_livre": config.TOLES_COUT_DEFAUT_LIVRE, "fausse_alerte": config.TOLES_COUT_FAUSSE_ALERTE,
             "confusion": config.TOLES_COUT_CONFUSION}
    if reentrainer:
        resultats = evaluation.evaluer_validation(*couts.values())
    else:
        resultats = json.loads(evaluation.FICHIER_EVALUATION.read_text(encoding="utf-8"))
        # Les seuils sauvegardés ne valent que pour les coûts avec lesquels ils ont été choisis.
        if resultats["couts"] != couts:
            raise ValueError(f"Coûts de config.py {couts} différents de ceux de {evaluation.FICHIER_EVALUATION.name} "
                             f"{resultats['couts']} : relancer avec --reentrainer.")
    evaluation.afficher(resultats)
    lignes = [{"système": f"{systeme} {nom}", **{k: r["seuil"][k] for k in ("seuil", "cout_total", "cout_par_tole",
                                                                              "toles_manquees", "confusions",
                                                                              "fausses_zones")}}
              for systeme in ("yolo", "hybride") for nom, r in resultats[systeme].items()]
    ref = resultats["reference"]["cout"]
    lignes.append({"système": "référence (SVM)", "seuil": None,
                   **{k: ref[k] for k in ("cout_total", "cout_par_tole", "toles_manquees", "confusions",
                                          "fausses_zones")}})
    ecrire_csv("toles_couts", lignes)


def etape_rares(reentrainer):
    """P2 : perte sur la classe rare (15 images), sans solution puis avec chaque solution déjà entraînée, puis la
    référence sans deep learning (SVM) en mode réduit."""
    from projet.rares.reduction import GRAINES, nom_variante
    from projet.rares.solutions import SOLUTIONS
    from projet.toles import detecteur

    for solution in ("base",) + SOLUTIONS:
        if not all((config.ESSAIS_YOLO / f"{nom_variante(g, solution)}.json").exists() for g in GRAINES):
            print(f"\n{solution} : pas encore d'essais YOLO pour les graines {list(GRAINES)}, étape sautée.")
            continue
        print()
        resultats = detecteur.comparaison_rares(solution)
        lignes = []
        for nom, r in resultats.items():
            perte = moyenne_ecart(r["perte"])
            lignes.append({"mesure": nom, "complet": moyenne_ecart(r["complet"])["moyenne"],
                           "reduit": moyenne_ecart(r["reduit"])["moyenne"],
                           "perte": perte["moyenne"], "perte_ecart_type": perte["ecart_type"]})
        ecrire_csv(f"rares_{solution}", lignes)
    print()
    rares_svm(reentrainer)


def rares_svm(reentrainer):
    """SVM de texture complet, réduit, + class_weight et + prototypes, contre YOLO avec la même métrique (rappel
    scratches et accuracy par tôle). Le SVM est toujours réentraîné (quelques secondes) et doit redonner
    rares_svm.json ; les prédictions YOLO sont relues du cache, sauf avec --reentrainer (environ 30 s à 75 s)."""
    from projet.rares import reference_svm

    resultats = reference_svm.evaluer_validation(recalculer_yolo=reentrainer)
    reference_svm.afficher(resultats)
    lignes = []
    for famille in ("svm", "yolo"):
        for variante, par_graine in resultats[famille].items():
            rappel = moyenne_ecart([r["rappel_par_classe"][resultats["classe_rare"]] for r in par_graine])
            accuracy = moyenne_ecart([r["accuracy"] for r in par_graine])
            retenue = variante == (resultats["choix"]["retenue"] if famille == "svm" else resultats["solution_yolo"])
            lignes.append({"systeme": f"{famille} {variante}", "retenu": retenue,
                           f"rappel_{resultats['classe_rare']}": rappel["moyenne"],
                           f"rappel_{resultats['classe_rare']}_ecart_type": rappel["ecart_type"],
                           "accuracy": accuracy["moyenne"], "accuracy_ecart_type": accuracy["ecart_type"]})
    ecrire_csv("rares_svm", lignes)


def etape_pompes(reentrainer):
    """P3 : choix du seuil et du modèle (cache), appliqué à la validation ; avec --reentrainer, tout est refait."""
    from projet.pompes import evaluation

    if reentrainer:
        # Réentraîne l'autoencodeur retenu, puis refait le choix du seuil, de k et du modèle sur la validation.
        evaluation.main(reentrainer=True)
        print()
    print("Choix enregistré, appliqué tel quel à la validation :")
    evaluation.verifier_cache()
    print(f"  -> {(config.SORTIES / 'pompes_validation.csv').relative_to(config.RACINE)}")


def etape_test(etapes, verifier_test=False):
    """Résultats sur le test : seul test_final.py lit le test (#20).

    Par défaut, affiche la première lecture enregistrée dans test_final.json (rien n'est relu ni recalculé) et
    écrit les mêmes CSV que test_final.py. Avec verifier_test, test_final.py relit le test et compare à la première
    lecture.
    """
    from projet import test_final

    if verifier_test or not test_final.TEST_OUVERT:
        test_final.main(etapes)  # test fermé : n'affiche que la configuration
        return
    if not test_final.FICHIER.exists():
        raise FileNotFoundError(f"{test_final.FICHIER.name} absent alors que le test est ouvert : lancer avec "
                                "--verifier-test pour faire la première lecture.")
    sauve = json.loads(test_final.FICHIER.read_text(encoding="utf-8"))
    affichages = {"toles": lecture_toles, "rares": lecture_rares, "pompes": lecture_pompes}
    print("Résultats sur le test enregistrés lors de la première lecture (test_final.json), sans relire le test ;\n"
          "--verifier-test relit le test et vérifie qu'il redonne les mêmes chiffres.")
    for nom in etapes:
        if nom not in sauve:
            print(f"\n--- {nom} : absent de {test_final.FICHIER.name} (première lecture à faire avec --verifier-test)")
            continue
        lecture = sauve[nom]
        print(f"\n--- {nom} (test, première lecture du {lecture['premiere_lecture']}, commit {lecture['commit']}) ---")
        affichages[nom](lecture["resultats"], test_final)


def lecture_toles(r, tf):
    """Mêmes tableaux que test_final.toles, à partir des résultats enregistrés."""
    import tp_utils as tp

    lignes = tf._tableau_map({"YOLO (3 graines)": list(r["detection"].values())})
    print("1. Détection, mAP@0.5 des 3 graines de YOLO :")
    print(pd.DataFrame(lignes).to_string(index=False))
    ecrire_csv("test_toles_detection", lignes)
    if "couts" not in r:
        return
    c = r["couts"]
    lignes = []
    for systeme in ("yolo", "hybride"):
        couts = [v["cout"] for v in c[systeme].values()]
        lignes.append({"système": systeme + (" (recommandé)" if systeme == tf.SYSTEME_RECOMMANDE else ""),
                       "coût par tôle (€)": tf._moy([x["cout_par_tole"] for x in couts]),
                       "tôles manquées": tf._moy([x["toles_manquees"] for x in couts]),
                       "confusions": tf._moy([x["confusions"] for x in couts]),
                       "fausses zones": tf._moy([x["fausses_zones"] for x in couts])})
    ref = c["reference"]["cout"]
    lignes.append({"système": "référence (SVM + localisation classique)",
                   "coût par tôle (€)": f"{ref['cout_par_tole']:.3f}", "tôles manquées": ref["toles_manquees"],
                   "confusions": ref["confusions"], "fausses zones": ref["fausses_zones"]})
    print("\n2. Coûts par tôle, seuils de la validation (YOLO et hybride : moyenne ± écart-type sur 3 graines) :")
    print(pd.DataFrame(lignes).to_string(index=False))
    ecrire_csv("test_toles_couts", lignes)
    svm = c["reference"]["classification_svm"]
    yolo = [v["classification"] for v in c["yolo"].values()]
    lignes = [{"classe": "accuracy", "SVM": f"{svm['accuracy']:.3f}",
               "YOLO (3 graines)": tf._moy([x["accuracy"] for x in yolo])}]
    for k in tp.NEU_CLASSES:
        lignes.append({"classe": f"rappel {k}", "SVM": f"{svm['rappel_par_classe'][k]:.3f}",
                       "YOLO (3 graines)": tf._moy([x["rappel_par_classe"][k] for x in yolo])})
    print("\n3. Classification par tôle (classe de l'image) :")
    print(pd.DataFrame(lignes).to_string(index=False))
    ecrire_csv("test_toles_classification", lignes)


def lecture_rares(r, tf):
    """Mêmes tableaux que test_final.rares et classification_rares, à partir des résultats enregistrés."""
    from projet.rares.reduction import CLASSE_RARE

    print(f"AP@0.5, 3 graines par condition. Solution retenue sur la validation : {r['recommandee']}")
    lignes = tf._tableau_map(r["ap"])
    print(pd.DataFrame(lignes).to_string(index=False))
    ecrire_csv("test_rares_ap", lignes)
    if "base" in r["ap"]:
        perte = [c["ap50_par_classe"][CLASSE_RARE] - b["ap50_par_classe"][CLASSE_RARE]
                 for c, b in zip(r["ap"]["complet"], r["ap"]["base"])]
        print(f"\n{CLASSE_RARE} : perte sans solution (complet - réduit) = {tf._moy(perte)}")
    if r["perte_regagnee"]:
        print(pd.DataFrame(r["perte_regagnee"]).to_string(index=False))
        ecrire_csv("test_rares_perte_regagnee", r["perte_regagnee"])
    c = r.get("classification")
    if not c:
        return
    colonnes = {"svm": ("complet", "reduit", c["svm_retenue"]), "yolo": ("complet", "reduit", r["recommandee"])}
    lignes = []
    for i, condition in enumerate(("complet", "réduit (15 images)",
                                   f"solution (SVM {c['svm_retenue']}, YOLO {r['recommandee']})")):
        ligne = {"condition": condition}
        for systeme, variantes in colonnes.items():
            res = [g["classification"] for g in c[systeme][variantes[i]]]
            ligne[f"{systeme.upper()} : rappel {CLASSE_RARE}"] = tf._moy([x["rappel_par_classe"][CLASSE_RARE]
                                                                         for x in res])
            ligne[f"{systeme.upper()} : accuracy"] = tf._moy([x["accuracy"] for x in res])
        lignes.append(ligne)
    print(f"\nTri par tôle, 3 graines : rappel {CLASSE_RARE} et accuracy, SVM contre YOLO :")
    print(pd.DataFrame(lignes).to_string(index=False))
    ecrire_csv("test_rares_classification", lignes)


def lecture_pompes(r, tf):
    """Bilan des pompes enregistré (le détail expérience par expérience demande --verifier-test)."""
    from projet.pompes import evaluation

    print(f"Modèle retenu sur la validation : {r['modele']}, choix (seuil, k) appliqué tel quel au test :")
    evaluation.afficher_choix(r["modele"], r["bilan"])
    ecrire_csv("test_pompes_bilan", [{"modele": r["modele"], **r["bilan"]}])
    print("  (détail expérience par expérience : --verifier-test, qui écrit test_pompes.csv)")


# ==========================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0.")
    parser.add_argument("--etape", choices=ETAPES + ("tout",), default="tout")
    parser.add_argument("--reentrainer", action="store_true",
                        help="refait les grilles et entraînements courts au lieu de recharger le cache")
    parser.add_argument("--verifier-test", action="store_true",
                        help="relit le test (test_final.py) et vérifie qu'il redonne la première lecture enregistrée")
    args = parser.parse_args(argv)
    etapes = ETAPES if args.etape == "tout" else (args.etape,)

    # errors="replace" : un caractère que la console ne sait pas afficher ne doit pas arrêter le pipeline.
    sys.stdout.reconfigure(errors="replace")
    ecran = sys.stdout
    with open(config.SORTIES / "run.log", "w", encoding="utf-8") as log:
        sys.stdout = Journal(ecran, log)
        try:
            bilan = executer(etapes, args.reentrainer, args.verifier_test)
        finally:
            sys.stdout = ecran
    return 0 if all(ok for _, ok, _ in bilan) else 1


def executer(etapes, reentrainer, verifier_test=False):
    fonctions = {"toles": etape_toles, "rares": etape_rares, "pompes": etape_pompes}
    bilan, debut_total = [], time.time()
    for nom in list(etapes) + ["test"]:
        option = " (--reentrainer)" if reentrainer and nom != "test" else ""
        option = " (--verifier-test)" if verifier_test and nom == "test" else option
        print(f"\n{'=' * 100}\nÉtape {nom}{option}\n{'=' * 100}")
        debut = time.time()
        try:
            etape_test(etapes, verifier_test) if nom == "test" else fonctions[nom](reentrainer)
            ok = True
        except Exception:
            traceback.print_exc(file=sys.stdout)
            print(f"\nÉtape {nom} en échec (voir ci-dessus) ; on passe à la suivante.")
            ok = False
        bilan.append((nom, ok, time.time() - debut))

    print(f"\n{'=' * 100}\nBilan")
    for nom, ok, duree in bilan:
        print(f"  {nom:<8} {'ok' if ok else 'ÉCHEC':<6} {duree:>6.0f} s")
    print(f"  total             {time.time() - debut_total:>6.0f} s ; résultats dans projet/sorties/")
    return bilan


if __name__ == "__main__":
    sys.exit(main())
