"""Défaut rare : on ne garde que 15 images de scratches à l'entraînement (3 tirages).

Val et test ne changent pas.

uv run python -m projet.rares.reduction
"""
import json
import random
from collections import Counter

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles.donnees import charger_classification, parties_neu, preparer_yolo

# scratches : bien détectée et stable entre graines (AP 0.892 ± 0.014), donc la perte se verra bien
CLASSE_RARE = "scratches"
N_RARE = 15
# chaque graine change les 15 images et l'entraînement
GRAINES = (0, 1, 2)
DOSSIER_LISTES = config.CACHE / "rares"


def nom_variante(graine: int, solution: str = "base") -> str:
    """ex. scratches15_base_g0"""
    return f"{CLASSE_RARE}{N_RARE}_{solution}_g{graine}"


def _train_par_classe() -> dict:
    """{classe : noms des images d'entraînement, triés}."""
    jeux, classes = charger_classification()
    noms = {c: [] for c in classes}
    for chemin, k in zip(*jeux["train"]):
        noms[classes[k]].append(chemin.stem)
    return {c: sorted(n) for c, n in noms.items()}


def tirer_rares(graine: int) -> list[str]:
    """Les 15 images gardées pour cette graine (relues dans cache/rares/ si elles existent)."""
    candidates = _train_par_classe()[CLASSE_RARE]
    fichier = DOSSIER_LISTES / f"{CLASSE_RARE}{N_RARE}_g{graine}.json"
    if fichier.exists():
        # on garde la liste versionnée, les poids ont été entraînés avec
        rares = json.loads(fichier.read_text(encoding="utf-8"))
        if len(set(rares)) != N_RARE or not set(rares) <= set(candidates):
            raise ValueError(f"{fichier} ne contient pas {N_RARE} images d'entraînement de {CLASSE_RARE}.")
        return rares
    # liste triée pour ne pas dépendre de l'archive
    rares = sorted(random.Random(graine).sample(candidates, N_RARE))
    DOSSIER_LISTES.mkdir(parents=True, exist_ok=True)
    fichier.write_text(json.dumps(rares, indent=1), encoding="utf-8")
    return rares


def images_train_reduites(graine: int) -> list[str]:
    """Les autres classes en entier + les 15 images rares."""
    autres = [n for c, noms in _train_par_classe().items() if c != CLASSE_RARE for n in noms]
    return sorted(autres + tirer_rares(graine))


def preparer_base(graine: int):
    """Jeu YOLO réduit sans solution, renvoie son config.yaml."""
    return preparer_yolo(nom_variante(graine), images_train_reduites(graine))


def verifier() -> None:
    """Vérifie que seul l'entraînement de la classe rare a changé."""
    parties = parties_neu()
    attendu = {p: {n for n, q in parties.items() if q == p} for p in ("train", "val", "test")}
    k_rare = tp.NEU_CLASSES.index(CLASSE_RARE)
    for graine in GRAINES:
        rares = set(tirer_rares(graine))
        dossier = preparer_base(graine).parent
        noms = {p: {i.stem for i in tp.lister_images(dossier, p)} for p in attendu}
        assert noms["val"] == attendu["val"] and noms["test"] == attendu["test"], "validation ou test modifié"

        # pas de boîte scratches dans les images des autres classes (sinon on aurait plus de 15 exemples)
        boites, hors_rares = Counter(), 0
        for image in tp.lister_images(dossier, "train"):
            classes = [int(k) for k in tp.lire_annotations(image)[1]]
            boites.update(classes)
            hors_rares += classes.count(k_rare) if image.stem not in rares else 0
        assert hors_rares == 0, f"{hors_rares} boîte(s) {CLASSE_RARE} hors des {N_RARE} images gardées"
        print(f"{nom_variante(graine)} : train {len(noms['train'])}, val {len(noms['val'])}, "
              f"test {len(noms['test'])} ; {len(rares)} images et {boites[k_rare]} boîtes {CLASSE_RARE}")
    print("Validation et test complets, aucune boîte de la classe rare ailleurs : OK.")


if __name__ == "__main__":
    verifier()
