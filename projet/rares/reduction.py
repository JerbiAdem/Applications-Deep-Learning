"""Tirage des 15 images (entraînement seulement), plusieurs graines, listes sauvegardées dans cache/.

On simule un défaut rare : la classe CLASSE_RARE ne garde que N_RARE images d'entraînement, les autres classes
gardent toutes les leurs. La validation et le test ne sont jamais réduits, sinon on ne pourrait plus mesurer ce
que le système vaut sur ce défaut.

Lancer `uv run python -m projet.rares.reduction` écrit les listes et les jeux YOLO, puis les vérifie.
"""
import json
import random
from collections import Counter

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles.donnees import charger_classification, parties_neu, preparer_yolo

# scratches : bien détectée avec toutes ses images et stable d'une graine à l'autre (AP@0.5 = 0.892 ± 0.014 sur
# la validation), donc la perte due à la réduction ne sera pas noyée dans le bruit.
CLASSE_RARE = "scratches"
N_RARE = 15
# Chaque graine tire 15 autres images et sert aussi de graine à l'entraînement : la dispersion mesurée contient
# donc le hasard du tirage et celui de l'entraînement. Mêmes graines que la référence complète (0, 1, 2).
GRAINES = (0, 1, 2)
DOSSIER_LISTES = config.CACHE / "rares"


def nom_variante(graine: int, solution: str = "base") -> str:
    """Nom unique d'une variante, pour le jeu YOLO et pour les poids : scratches15_base_g0."""
    return f"{CLASSE_RARE}{N_RARE}_{solution}_g{graine}"


def _train_par_classe() -> dict:
    """{classe : noms des images d'entraînement, triés}."""
    jeux, classes = charger_classification()
    noms = {c: [] for c in classes}
    for chemin, k in zip(*jeux["train"]):
        noms[classes[k]].append(chemin.stem)
    return {c: sorted(n) for c, n in noms.items()}


def tirer_rares(graine: int) -> list[str]:
    """Les N_RARE images de CLASSE_RARE gardées pour cette graine, lues dans cache/rares/ si déjà tirées."""
    candidates = _train_par_classe()[CLASSE_RARE]
    fichier = DOSSIER_LISTES / f"{CLASSE_RARE}{N_RARE}_g{graine}.json"
    if fichier.exists():
        # La liste versionnée fait foi : les poids sauvegardés ont été entraînés avec elle.
        rares = json.loads(fichier.read_text(encoding="utf-8"))
        if len(set(rares)) != N_RARE or not set(rares) <= set(candidates):
            raise ValueError(f"{fichier} ne contient pas {N_RARE} images d'entraînement de {CLASSE_RARE}.")
        return rares
    # Tirage dans une liste triée par nom : il ne dépend pas de la façon dont l'archive est rangée.
    rares = sorted(random.Random(graine).sample(candidates, N_RARE))
    DOSSIER_LISTES.mkdir(parents=True, exist_ok=True)
    fichier.write_text(json.dumps(rares, indent=1), encoding="utf-8")
    return rares


def images_train_reduites(graine: int) -> list[str]:
    """Toutes les images d'entraînement des autres classes, plus les N_RARE images gardées."""
    autres = [n for c, noms in _train_par_classe().items() if c != CLASSE_RARE for n in noms]
    return sorted(autres + tirer_rares(graine))


def preparer_base(graine: int):
    """Jeu YOLO réduit sans aucune solution (« réduit naïf ») : renvoie le chemin de son config.yaml."""
    return preparer_yolo(nom_variante(graine), images_train_reduites(graine))


def verifier() -> None:
    """Effectifs de chaque variante, et preuve que seul l'entraînement de la classe rare a changé."""
    parties = parties_neu()
    attendu = {p: {n for n, q in parties.items() if q == p} for p in ("train", "val", "test")}
    k_rare = tp.NEU_CLASSES.index(CLASSE_RARE)
    for graine in GRAINES:
        rares = set(tirer_rares(graine))
        dossier = preparer_base(graine).parent
        noms = {p: {i.stem for i in tp.lister_images(dossier, p)} for p in attendu}
        assert noms["val"] == attendu["val"] and noms["test"] == attendu["test"], "validation ou test modifié"

        # Une image NEU peut contenir plusieurs types de défauts. Une boîte de la classe rare dans l'image d'une
        # autre classe donnerait des exemples en plus des N_RARE images : on vérifie qu'il n'y en a pas.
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
