"""Chargement NEU-DET avec le découpage unique tp.decoupage_neu().

C'est le seul endroit du projet qui découpe NEU-DET : classification, détection et défauts rares passent tous
par ici, avec les paramètres de config.py, et sont donc mesurés sur les mêmes images de validation et de test.

Lancer `uv run python -m projet.toles.donnees` vérifie le découpage et le jeu YOLO complet.
"""
import shutil
from collections import Counter
from pathlib import Path

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp

PARTIES = ("train", "val", "test")


def parties_neu() -> dict:
    """{nom de l'image sans extension : "train" | "val" | "test"}, le découpage commun du projet."""
    return tp.decoupage_neu(n_test_par_classe=config.NEU_N_TEST, n_val_par_classe=config.NEU_N_VAL,
                            graine=config.NEU_GRAINE)


def charger_classification():
    """Chemins des images et classes, par partie : ({"train": (images, y), "val": ..., "test": ...}, classes).

    n_train_par_classe vaut NEU_N_TRAIN (toutes les images restantes) et non 30 comme par défaut : sinon le
    classifieur verrait moins d'images que le détecteur, et la comparaison ne serait pas équitable.
    """
    im_tr, y_tr, im_va, y_va, im_te, y_te, classes = tp.charger_neu(
        n_train_par_classe=config.NEU_N_TRAIN, n_test_par_classe=config.NEU_N_TEST,
        graine=config.NEU_GRAINE, n_val_par_classe=config.NEU_N_VAL)
    return {"train": (im_tr, y_tr), "val": (im_va, y_va), "test": (im_te, y_te)}, classes


def _parties_du_jeu(dossier: Path) -> dict:
    """{nom : partie} des images effectivement présentes dans un jeu YOLO déjà écrit."""
    return {p.stem: partie for partie in PARTIES if (dossier / "images" / partie).exists()
            for p in tp.lister_images(dossier, partie)}


def preparer_yolo(nom: str = "complet", images_train=None) -> Path:
    """Écrit (ou réutilise) le jeu YOLO cache/neu_yolo/<nom>/ et renvoie le chemin de son config.yaml.

    images_train (noms ou chemins d'images) restreint l'entraînement à ces images, par exemple pour les défauts
    rares : la validation et le test restent toujours complets, sinon on ne mesurerait plus le défaut réduit.
    Chaque variante doit avoir son propre nom, car un jeu déjà écrit est réutilisé tel quel.
    """
    if not nom or Path(nom).name != nom or nom in {".", ".."}:
        raise ValueError(f"Nom de jeu invalide : {nom!r} (un simple nom de dossier est attendu).")
    parties = parties_neu()

    if images_train is not None:
        garder = {Path(str(i)).stem for i in images_train}
        # Garde-fou : une image de validation ou de test dans l'entraînement fausserait toutes les mesures.
        hors_train = sorted(n for n in garder if parties.get(n) != "train")
        if hors_train:
            raise ValueError(f"{len(hors_train)} image(s) de images_train ne sont pas dans l'entraînement "
                             f"du découpage commun : {hors_train[:5]}")
        # voc_vers_yolo ignore les images absentes de parties : on retire donc seulement les images
        # d'entraînement non gardées, sans toucher à la validation ni au test.
        parties = {n: p for n, p in parties.items() if p != "train" or n in garder}

    dossier = config.CACHE_DONNEES / "neu_yolo" / nom
    yaml = dossier / "config.yaml"
    if yaml.exists():
        # Réutiliser un jeu écrit avec d'autres images (même nom, autre variante) ferait mesurer une variante à
        # la place d'une autre : on le vérifie plutôt que de le supposer.
        if _parties_du_jeu(dossier) != parties:
            raise ValueError(f"{dossier} existe déjà avec d'autres images : choisir un autre nom ou le supprimer.")
        return yaml
    if dossier.exists():
        # Sans config.yaml, c'est un jeu interrompu en cours d'écriture ; voc_vers_yolo exige un dossier vide.
        shutil.rmtree(dossier)
    dossier.mkdir(parents=True)
    return tp.voc_vers_yolo(config.NEU_DOSSIER, dossier, tp.NEU_CLASSES, parties=parties)


def _compter_boites(dossier: Path, partie: str):
    """(nombre de boîtes, nombre d'images sans boîte) d'une partie d'un jeu YOLO."""
    n_boites, sans_boite = 0, 0
    for image in tp.lister_images(dossier, partie):
        n = len(tp.lire_annotations(image)[1])
        n_boites += n
        sans_boite += n == 0
    return n_boites, sans_boite


def verifier() -> None:
    """Effectifs par partie et par classe, mêmes images en classification et en détection, boîtes YOLO."""
    parties = parties_neu()
    jeux, classes = charger_classification()
    dossier = preparer_yolo("complet").parent
    yolo = _parties_du_jeu(dossier)
    attendu = {"train": config.NEU_N_TRAIN, "val": config.NEU_N_VAL, "test": config.NEU_N_TEST}

    print(f"{'partie':<6} {'images':>6}  " + "  ".join(f"{c[:10]:>10}" for c in classes)
          + f"  {'boîtes':>6} {'sans boîte':>10}")
    total_boites = 0
    for partie in PARTIES:
        images, y = jeux[partie]
        noms = {Path(p).stem for p in images}
        # Le cœur de la vérification : une même image ne peut pas changer de partie selon la tâche.
        assert noms == {n for n, p in parties.items() if p == partie}, f"{partie} : classification ≠ découpage"
        assert noms == {n for n, p in yolo.items() if p == partie}, f"{partie} : classification ≠ jeu YOLO"
        effectifs = Counter(y)
        assert all(effectifs[k] == attendu[partie] for k in range(len(classes))), f"{partie} : effectifs {effectifs}"
        n_boites, sans_boite = _compter_boites(dossier, partie)
        total_boites += n_boites
        print(f"{partie:<6} {len(images):>6}  " + "  ".join(f"{effectifs[k]:>10}" for k in range(len(classes)))
              + f"  {n_boites:>6} {sans_boite:>10}")
    print(f"\nTotal : {len(parties)} images, {total_boites} boîtes.")
    print("Mêmes images par partie en classification, dans le découpage et dans le jeu YOLO : OK.")
    print(f"Jeu YOLO : {dossier / 'config.yaml'}")


if __name__ == "__main__":
    verifier()
