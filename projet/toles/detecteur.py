"""YOLOv8n : entraînement (aussi utilisé pour les défauts rares) et mesure sur la validation.

uv run python -m projet.toles.detecteur  -> mini-entraînement de test (2 epochs, 10 %), puis synthèse des graines
"""
import json
import shutil
import time
from pathlib import Path

import torch

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles.donnees import preparer_yolo

TAILLE_MAX_MO = 100  # limite GitHub


def _appareil():
    return 0 if torch.cuda.is_available() else "cpu"


def entrainer_yolo(config_yaml: Path, nom: str, epochs: int, imgsz: int, graine: int,
                   reentrainer: bool = False, fraction: float = 1.0) -> Path:
    """Renvoie projet/modeles/<nom>.pt. Si les poids existent on les reprend (sauf reentrainer=True).
    Une fiche <nom>.json garde les paramètres d'entraînement."""
    poids = config.MODELES / f"{nom}.pt"
    fiche = poids.with_suffix(".json")
    attendu = {"jeu": Path(config_yaml).parent.name, "epochs": epochs, "imgsz": imgsz, "graine": graine,
               "fraction": fraction, "poids_depart": config.YOLO_BASE}
    if poids.exists() and not reentrainer:
        # on vérifie que ce sont bien les bons poids (même nom mais autre graine par ex.)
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
    # toujours partir de COCO
    if len(modele.names) != 80:
        raise ValueError(f"{config.YOLO_BASE} n'est pas le modèle COCO attendu ({len(modele.names)} classes).")

    debut = time.time()
    # train() ne lit pas la partie test. amp=False et batch fixe pour avoir le même résultat CPU / GPU.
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
    """mAP@0.5 global et par classe, sur la validation seulement."""
    modele = tp.charger_yolo(str(poids))
    if list(modele.names.values()) != tp.NEU_CLASSES:
        raise ValueError(f"{poids} n'a pas les classes de NEU-DET : {list(modele.names.values())}")
    r = modele.val(data=str(config_yaml), split="val", imgsz=imgsz, batch=16, workers=0, device=_appareil(),
                   plots=False, verbose=False, project=str(config.YOLO_RUNS), name=f"val_{Path(poids).stem}",
                   exist_ok=True)
    # ap_class_index car une classe sans boîte serait absente de ap50
    par_classe = {tp.NEU_CLASSES[int(k)]: float(ap) for k, ap in zip(r.box.ap_class_index, r.box.ap50)}
    return {"map50": float(r.box.map50), "map50_95": float(r.box.map), "ap50_par_classe": par_classe}


def afficher(resultats: dict) -> None:
    for classe in tp.NEU_CLASSES:
        print(f"  {classe:<16} AP@0.5 = {resultats['ap50_par_classe'].get(classe, float('nan')):.3f}")
    print(f"  {'mAP@0.5':<16}        {resultats['map50']:.3f}   (mAP@0.5:0.95 = {resultats['map50_95']:.3f})")


# 416 px, 100 epochs ; graine 0 = essai A = yolo_complet.pt
ESSAIS_PAR_GRAINE = {0: "A.json", 1: "yolo_complet_g1.json", 2: "yolo_complet_g2.json"}


def synthese_graines() -> dict:
    """mAP@0.5 moyen ± écart-type (ddof=1) sur les 3 graines, pour avoir une idée du bruit."""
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
    """Mesure <nom>.pt sur la validation et sauve le JSON (relu ensuite sans GPU)."""
    poids = config.MODELES / f"{nom}.pt"
    # même taille qu'à l'entraînement
    imgsz = json.loads(poids.with_suffix(".json").read_text(encoding="utf-8"))["imgsz"]
    essai = evaluer_yolo_val(poids, config_yaml, imgsz)

    # durée lue dans results.csv d'ultralytics si il existe encore, sinon on garde l'ancienne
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
    """Complet vs réduit, graine par graine (même graine des deux côtés, une partie du hasard s'annule).
    On affiche toutes les classes, réduire scratches peut changer les autres aussi."""
    import statistics

    # import ici pour éviter un import circulaire avec rares/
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
    # test rapide de tout le code, les chiffres ne veulent rien dire
    yaml = preparer_yolo("complet")
    poids = entrainer_yolo(yaml, "essai_rapide", epochs=2, imgsz=320, graine=config.YOLO_GRAINE,
                           reentrainer=True, fraction=0.1)
    print(f"Poids : {poids} ({poids.stat().st_size / 1e6:.1f} Mo)")
    afficher(evaluer_yolo_val(poids, yaml, imgsz=320))
    poids.unlink()
    poids.with_suffix(".json").unlink()
    print("Chemin du code vérifié ; poids d'essai supprimés.\n")
    # les vrais résultats (depuis les JSON)
    synthese_graines()
    comparaison_rares()
