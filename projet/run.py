"""Point d'entrée unique : relance tout, des sauvegardes jusqu'aux résultats sur le test.

    uv run python -m projet.run [--etape toles|rares|pompes|tout] [--reentrainer]

Chaque étape recharge les poids (projet/modeles/) et les calculs longs (projet/cache/) versionnés, puis vérifie
qu'ils redonnent les chiffres de validation du journal. Rien n'est re-réglé : les choix (hyperparamètres, seuils,
modèle retenu) sont ceux écrits dans le cache. Les résultats vont dans projet/sorties/ (un CSV par étape, et
run.log, copie de tout ce qui s'affiche).

--reentrainer refait ce qui est faisable en une commande : les grilles de la référence des tôles (environ 25 s), les
seuils des tôles au coût minimal (environ 75 s), les prédictions YOLO de la référence des défauts rares (environ
30 à 75 s) et l'autoencodeur des pompes (quelques minutes sur CPU), puis le choix du seuil des pompes. Les
entraînements YOLO (environ 25 min de GPU chacun) se relancent depuis toles/detecteur.py et rares/ : ils sont dans
le code, mais trop longs pour le pipeline.

Le test n'est lu que par test_final.py, appelé en dernier. Une étape qui échoue (par exemple NEU-DET absent de
donnees/NEU/) n'empêche pas les suivantes ; la commande se termine alors avec un code d'erreur.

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


def etape_test(etapes):
    """Résultats sur le test : seul test_final.py lit le test (#20)."""
    from projet import test_final

    if not hasattr(test_final, "main"):
        print("test_final.py n'est pas encore écrit (#20) : pas de résultats sur le test.")
        return
    test_final.main(etapes)


# ==========================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0.")
    parser.add_argument("--etape", choices=ETAPES + ("tout",), default="tout")
    parser.add_argument("--reentrainer", action="store_true",
                        help="refait les grilles et entraînements courts au lieu de recharger le cache")
    args = parser.parse_args(argv)
    etapes = ETAPES if args.etape == "tout" else (args.etape,)

    # errors="replace" : un caractère que la console ne sait pas afficher ne doit pas arrêter le pipeline.
    sys.stdout.reconfigure(errors="replace")
    ecran = sys.stdout
    with open(config.SORTIES / "run.log", "w", encoding="utf-8") as log:
        sys.stdout = Journal(ecran, log)
        try:
            bilan = executer(etapes, args.reentrainer)
        finally:
            sys.stdout = ecran
    return 0 if all(ok for _, ok, _ in bilan) else 1


def executer(etapes, reentrainer):
    fonctions = {"toles": etape_toles, "rares": etape_rares, "pompes": etape_pompes}
    bilan, debut_total = [], time.time()
    for nom in list(etapes) + ["test"]:
        print(f"\n{'=' * 100}\nÉtape {nom}{' (--reentrainer)' if reentrainer and nom != 'test' else ''}\n{'=' * 100}")
        debut = time.time()
        try:
            etape_test(etapes) if nom == "test" else fonctions[nom](reentrainer)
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
