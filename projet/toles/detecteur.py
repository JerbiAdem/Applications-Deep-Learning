"""Détecteur YOLO : entraînement sur un jeu de preparer_yolo() et mesure sur la validation.

entrainer_yolo sert aussi aux défauts rares (rares/), avec un jeu YOLO à l'entraînement réduit.
Ce module ne lit jamais le test : seul projet/test_final.py le fait, une fois, à la fin.

Lancer `uv run python -m projet.toles.detecteur` fait un mini-entraînement (2 epochs, 10 % de l'entraînement)
pour vérifier tout le chemin du code, puis supprime ses poids et affiche la synthèse des graines.
La synthèse seule, sans entraînement :
    uv run python -c "from projet.toles.detecteur import synthese_graines; synthese_graines()"
La comparaison complet / réduit des défauts rares, de même :
    uv run python -c "from projet.toles.detecteur import comparaison_rares; comparaison_rares()"
Des poids déjà entraînés se remesurent sur la validation avec enregistrer_essai(nom, config_yaml).
"""
import json
import shutil
import time
from pathlib import Path

import torch

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles.donnees import preparer_yolo

TAILLE_MAX_MO = 100  # limite GitHub par fichier : au-delà, les poids ne pourraient pas être versionnés


def _appareil():
    """GPU s'il y en a un (entraînement de nuit), sinon CPU (machine de l'école, environnement du prof)."""
    return 0 if torch.cuda.is_available() else "cpu"


def entrainer_yolo(config_yaml: Path, nom: str, epochs: int, imgsz: int, graine: int,
                   reentrainer: bool = False, fraction: float = 1.0) -> Path:
    """Entraîne YOLOv8n sur config_yaml (renvoyé par preparer_yolo) et renvoie projet/modeles/<nom>.pt.

    Si ces poids existent déjà, ils sont renvoyés sans réentraîner (relance en moins de 15 min), sauf avec
    reentrainer=True. fraction < 1 n'entraîne que sur une partie de l'entraînement : réservé aux essais rapides.
    Chaque poids a sa fiche projet/modeles/<nom>.json (jeu, epochs, imgsz, graine, fraction, poids de départ).
    """
    poids = config.MODELES / f"{nom}.pt"
    fiche = poids.with_suffix(".json")
    attendu = {"jeu": Path(config_yaml).parent.name, "epochs": epochs, "imgsz": imgsz, "graine": graine,
               "fraction": fraction, "poids_depart": config.YOLO_BASE}
    if poids.exists() and not reentrainer:
        # Réutiliser des poids entraînés avec d'autres paramètres (même nom, autre variante ou autre graine)
        # ferait mesurer un modèle à la place d'un autre : la fiche le vérifie, comme preparer_yolo pour les jeux.
        if not fiche.exists():
            raise ValueError(f"{poids} n'a pas de fiche {fiche.name} : impossible de vérifier comment il a été "
                             "entraîné. Le réentraîner (reentrainer=True) ou choisir un autre nom.")
        lue = json.loads(fiche.read_text(encoding="utf-8"))
        ecarts = {k: (lue.get(k), v) for k, v in attendu.items() if lue.get(k) != v}
        if ecarts:
            raise ValueError(f"{poids} existe déjà avec d'autres paramètres (fiche, demandé) : {ecarts}. "
                             "Choisir un autre nom ou passer reentrainer=True.")
        return poids

    modele = tp.charger_yolo(config.YOLO_BASE)
    # Garde-fou : on repart toujours des 80 classes COCO, jamais de poids déjà adaptés à NEU.
    if len(modele.names) != 80:
        raise ValueError(f"{config.YOLO_BASE} n'est pas le modèle COCO attendu ({len(modele.names)} classes).")

    debut = time.time()
    # Ultralytics n'utilise ici que train (apprentissage) et val (choix de best.pt, sur le mAP@0.5:0.95) : la
    # partie test du config.yaml n'est jamais lue par train(). Mêmes réglages sur CPU et GPU (batch 16, sans
    # précision mixte), pour que les deux environnements donnent le même entraînement à la graine près.
    modele.train(data=str(config_yaml), epochs=epochs, imgsz=imgsz, seed=graine, deterministic=True,
                 fraction=fraction, batch=16, amp=False, workers=0, device=_appareil(), plots=False,
                 project=str(config.YOLO_RUNS), name=nom, exist_ok=True, verbose=False)
    print(f"Entraînement {nom} : {time.time() - debut:.0f} s sur {'GPU' if _appareil() == 0 else 'CPU'}")

    meilleur = config.YOLO_RUNS / nom / "weights" / "best.pt"
    taille_mo = meilleur.stat().st_size / 1e6
    if taille_mo >= TAILLE_MAX_MO:
        raise ValueError(f"{meilleur} fait {taille_mo:.1f} Mo : trop gros pour être versionné.")
    shutil.copy(meilleur, poids)
    fiche.write_text(json.dumps(attendu, indent=1), encoding="utf-8")
    return poids


def evaluer_yolo_val(poids: Path, config_yaml: Path, imgsz: int) -> dict:
    """mAP@0.5 global et par classe, sur la VALIDATION uniquement (split="val" écrit en dur, jamais "test")."""
    modele = tp.charger_yolo(str(poids))
    # Des poids COCO ou d'un autre jeu donneraient des indices de classes sans rapport avec NEU.
    if list(modele.names.values()) != tp.NEU_CLASSES:
        raise ValueError(f"{poids} n'a pas les classes de NEU-DET : {list(modele.names.values())}")
    r = modele.val(data=str(config_yaml), split="val", imgsz=imgsz, batch=16, workers=0, device=_appareil(),
                   plots=False, verbose=False, project=str(config.YOLO_RUNS), name=f"val_{Path(poids).stem}",
                   exist_ok=True)
    # ap_class_index donne la classe de chaque valeur de ap50 (une classe sans boîte en serait absente).
    par_classe = {tp.NEU_CLASSES[int(k)]: float(ap) for k, ap in zip(r.box.ap_class_index, r.box.ap50)}
    return {"map50": float(r.box.map50), "map50_95": float(r.box.map), "ap50_par_classe": par_classe}


def afficher(resultats: dict) -> None:
    """Tableau lisible du mAP@0.5 par classe : une moyenne peut cacher une classe jamais détectée."""
    for classe in tp.NEU_CLASSES:
        print(f"  {classe:<16} AP@0.5 = {resultats['ap50_par_classe'].get(classe, float('nan')):.3f}")
    print(f"  {'mAP@0.5':<16}        {resultats['map50']:.3f}   (mAP@0.5:0.95 = {resultats['map50_95']:.3f})")


# Essais du réglage retenu (416 px, 100 epochs) par graine ; la graine 0 est l'essai A, devenu yolo_complet.pt.
ESSAIS_PAR_GRAINE = {0: "A.json", 1: "yolo_complet_g1.json", 2: "yolo_complet_g2.json"}


def synthese_graines() -> dict:
    """mAP@0.5 moyen ± écart-type sur les graines, global et par classe, lu dans config.ESSAIS_YOLO.

    Un seul entraînement ne dit pas si un écart vient du réglage ou du hasard : la dispersion entre graines donne
    l'ordre de grandeur du bruit. Écart-type avec ddof=1 (statistics.stdev), car 3 graines sont un échantillon.
    """
    import json
    import statistics

    essais = [json.loads((config.ESSAIS_YOLO / f).read_text(encoding="utf-8")) for f in ESSAIS_PAR_GRAINE.values()]
    series = {"mAP@0.5": [e["map50"] for e in essais], "mAP@0.5:0.95": [e["map50_95"] for e in essais]}
    series |= {c: [e["ap50_par_classe"][c] for e in essais] for c in tp.NEU_CLASSES}
    print(f"Réglage retenu, graines {list(ESSAIS_PAR_GRAINE)} (validation) :")
    synthese = {}
    for nom, valeurs in series.items():
        synthese[nom] = (statistics.mean(valeurs), statistics.stdev(valeurs))
        print(f"  {nom:<16} " + " / ".join(f"{v:.3f}" for v in valeurs)
              + f"  ->  {synthese[nom][0]:.3f} ± {synthese[nom][1]:.3f}")
    return synthese


def _lire_essai(fichier: str) -> dict:
    return json.loads((config.ESSAIS_YOLO / fichier).read_text(encoding="utf-8"))


def enregistrer_essai(nom: str, config_yaml: Path) -> dict:
    """Mesure projet/modeles/<nom>.pt sur la validation et écrit config.ESSAIS_YOLO/<nom>.json.

    Ce fichier versionné est ce que lisent synthese_graines et comparaison_rares : les chiffres du journal se
    recalculent sans GPU ni réentraînement. config_yaml est le jeu de la variante (preparer_yolo, preparer_base
    ou preparer_solution) ; leur validation est la même partout, seule la partie train change.
    """
    poids = config.MODELES / f"{nom}.pt"
    # imgsz lu dans la fiche des poids : mesurer à une autre résolution que l'entraînement fausserait la comparaison.
    imgsz = json.loads(poids.with_suffix(".json").read_text(encoding="utf-8"))["imgsz"]
    essai = evaluer_yolo_val(poids, config_yaml, imgsz)

    # La durée d'entraînement ne se remesure pas à partir des poids : on la lit dans le results.csv d'Ultralytics
    # (temps cumulé à la dernière epoch) s'il est encore là, sinon on garde celle déjà notée dans l'essai.
    resultats = config.YOLO_RUNS / nom / "results.csv"
    fichier = config.ESSAIS_YOLO / f"{nom}.json"
    if resultats.exists():
        derniere = resultats.read_text(encoding="utf-8").strip().splitlines()
        colonnes = [c.strip() for c in derniere[0].split(",")]
        essai["duree_s"] = round(float(derniere[-1].split(",")[colonnes.index("time")]))
    elif fichier.exists() and "duree_s" in (ancien := json.loads(fichier.read_text(encoding="utf-8"))):
        essai["duree_s"] = ancien["duree_s"]

    config.ESSAIS_YOLO.mkdir(parents=True, exist_ok=True)
    fichier.write_text(json.dumps(essai, indent=1), encoding="utf-8")
    return essai


def comparaison_rares(solution: str = "base") -> dict:
    """Complet contre réduit (classe rare à 15 images d'entraînement), graine par graine, sur la validation.

    On compare chaque graine à la même graine complète, puis on moyenne les pertes : les deux entraînements
    partagent leur graine, donc une partie du hasard s'annule. Toutes les classes sont affichées, car retirer
    des images d'une classe change aussi ce que le modèle apprend des autres (confusions, fond).
    """
    import statistics

    # Import ici : les noms des variantes appartiennent à rares/ (Aziz), qui importe lui-même toles/.
    from projet.rares.reduction import CLASSE_RARE, GRAINES, nom_variante

    if tuple(ESSAIS_PAR_GRAINE) != tuple(GRAINES):
        raise ValueError(f"Graines différentes : complet {list(ESSAIS_PAR_GRAINE)}, réduit {list(GRAINES)}.")
    complets = [_lire_essai(ESSAIS_PAR_GRAINE[g]) for g in GRAINES]
    reduits = [_lire_essai(f"{nom_variante(g, solution)}.json") for g in GRAINES]

    def moy(v):
        return f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}"

    def ligne(nom, c, r):
        perte = [a - b for a, b in zip(c, r)]
        print(f"  {nom:<16} complet {' / '.join(f'{v:.3f}' for v in c)} -> {moy(c)} | "
              f"réduit {' / '.join(f'{v:.3f}' for v in r)} -> {moy(r)} | "
              f"perte {' / '.join(f'{v:+.3f}' for v in perte)} -> {moy(perte)}")
        return {"complet": c, "reduit": r, "perte": perte}

    print(f"Complet contre {CLASSE_RARE} réduit ({solution}), graines {list(GRAINES)}, validation "
          "(perte = complet - réduit, moyenne ± écart-type ddof=1) :")
    resultats = {"mAP@0.5": ligne("mAP@0.5", [e["map50"] for e in complets], [e["map50"] for e in reduits])}
    for c in [CLASSE_RARE] + [c for c in tp.NEU_CLASSES if c != CLASSE_RARE]:
        resultats[c] = ligne(c, [e["ap50_par_classe"][c] for e in complets],
                             [e["ap50_par_classe"][c] for e in reduits])
    return resultats


if __name__ == "__main__":
    # Vérification rapide du chemin complet (préparation, entraînement, copie des poids, mesure sur la
    # validation). Les chiffres d'un tel essai n'ont aucun sens et ne vont pas dans le journal.
    yaml = preparer_yolo("complet")
    poids = entrainer_yolo(yaml, "essai_rapide", epochs=2, imgsz=320, graine=config.YOLO_GRAINE,
                           reentrainer=True, fraction=0.1)
    print(f"Poids : {poids} ({poids.stat().st_size / 1e6:.1f} Mo)")
    afficher(evaluer_yolo_val(poids, yaml, imgsz=320))
    poids.unlink()  # poids d'essai et leur fiche : à ne jamais versionner
    poids.with_suffix(".json").unlink()
    print("Chemin du code vérifié ; poids d'essai supprimés.\n")
    # Rappel des vrais essais, recalculé depuis les JSON versionnés (les chiffres du journal).
    synthese_graines()
    comparaison_rares()
