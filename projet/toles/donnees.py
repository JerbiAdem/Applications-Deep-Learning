"""NEU-DET avec le découpage unique du projet (figé dans config.NEU_DECOUPAGE).

Tout le projet passe par ici -> mêmes images de val / test pour tout le monde.
uv run python -m projet.toles.donnees  pour vérifier.
"""
import json
import shutil
from collections import Counter
from pathlib import Path

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp

PARTIES = ("train", "val", "test")


def parties_neu() -> dict:
    """{nom: "train" | "val" | "test"}"""
    if not config.NEU_DECOUPAGE.exists():
        # mode "x" : on n'écrase jamais le découpage versionné
        parties = tp.decoupage_neu(n_test_par_classe=config.NEU_N_TEST, n_val_par_classe=config.NEU_N_VAL,
                                   graine=config.NEU_GRAINE)
        with open(config.NEU_DECOUPAGE, "x", encoding="utf-8") as f:
            json.dump(parties, f, indent=1, sort_keys=True)
    return json.loads(config.NEU_DECOUPAGE.read_text(encoding="utf-8"))


def _images_neu(parties: dict) -> dict:
    """{nom: (chemin, classe)}, en vérifiant que ce sont les images du découpage."""
    # l'ordre dépend de l'archive, donc on passe par les noms
    chemins, y = tp._neu_images()
    images = {p.stem: (p, c) for p, c in zip(chemins, y)}
    manquantes = sorted(parties.keys() - images.keys())
    en_trop = sorted(images.keys() - parties.keys())
    if manquantes or en_trop:
        raise ValueError(f"L'archive de {config.NEU_DOSSIER} ne correspond pas au découpage figé "
                         f"{config.NEU_DECOUPAGE.name} : {len(manquantes)} image(s) manquante(s) {manquantes[:5]}, "
                         f"{len(en_trop)} image(s) absente(s) du découpage {en_trop[:5]}.")
    return images


def charger_classification():
    """({"train": (images, y), "val": ..., "test": ...}, classes).
    Pas tp.charger_neu car il redécoupe ; ici mêmes images que pour YOLO, triées par nom."""
    parties = parties_neu()
    images = _images_neu(parties)
    jeux = {}
    for partie in PARTIES:
        noms = sorted(n for n, p in parties.items() if p == partie)
        jeux[partie] = ([images[n][0] for n in noms], [images[n][1] for n in noms])
    return jeux, list(tp.NEU_CLASSES)


def _parties_du_jeu(dossier: Path) -> dict:
    """{nom: partie} d'un jeu YOLO déjà écrit."""
    return {p.stem: partie for partie in PARTIES if (dossier / "images" / partie).exists()
            for p in tp.lister_images(dossier, partie)}


def preparer_yolo(nom: str = "complet", images_train=None) -> Path:
    """Écrit (ou reprend) cache/neu_yolo/<nom>/ et renvoie son config.yaml.
    images_train réduit seulement l'entraînement (défauts rares), val et test restent complets.
    Un nom différent par variante."""
    if not nom or Path(nom).name != nom or nom in {".", ".."}:
        raise ValueError(f"Nom de jeu invalide : {nom!r} (un simple nom de dossier est attendu).")
    parties = parties_neu()

    if images_train is not None:
        garder = {Path(str(i)).stem for i in images_train}
        if not garder:
            raise ValueError("images_train est vide : aucune image d'entraînement ne serait gardée.")
        # pas d'image de val / test dans le train
        hors_train = sorted(n for n in garder if parties.get(n) != "train")
        if hors_train:
            raise ValueError(f"{len(hors_train)} image(s) de images_train ne sont pas dans l'entraînement "
                             f"du découpage commun : {hors_train[:5]}")
        # voc_vers_yolo ignore les images absentes de parties
        parties = {n: p for n, p in parties.items() if p != "train" or n in garder}

    dossier = config.CACHE_DONNEES / "neu_yolo" / nom
    yaml = dossier / "config.yaml"
    if yaml.exists():
        # même nom mais autres images = mauvaise variante
        if _parties_du_jeu(dossier) != parties:
            raise ValueError(f"{dossier} existe déjà avec d'autres images : choisir un autre nom ou le supprimer.")
        return yaml
    _images_neu(parties_neu())  # vérifie l'archive avant (voc_vers_yolo ne dit rien sinon)
    if dossier.exists():
        # jeu interrompu, et voc_vers_yolo veut un dossier vide
        shutil.rmtree(dossier)
    dossier.mkdir(parents=True)
    return tp.voc_vers_yolo(config.NEU_DOSSIER, dossier, tp.NEU_CLASSES, parties=parties)


def _compter_boites(dossier: Path, partie: str):
    """(nb de boîtes, nb d'images sans boîte)"""
    n_boites, sans_boite = 0, 0
    for image in tp.lister_images(dossier, partie):
        n = len(tp.lire_annotations(image)[1])
        n_boites += n
        sans_boite += n == 0
    return n_boites, sans_boite


def verifier() -> None:
    """Effectifs, mêmes images en classif et en détection, nombre de boîtes."""
    parties = parties_neu()
    jeux, classes = charger_classification()
    dossier = preparer_yolo("complet").parent
    yolo = _parties_du_jeu(dossier)
    attendu = {"train": config.NEU_N_TRAIN, "val": config.NEU_N_VAL, "test": config.NEU_N_TEST}

    print(f"{'partie':<6} {'images':>6}  " + "  ".join(f"{c[:10]:>10}" for c in classes)
          + f"  {'boîtes':>6} {'sans boîte':>10}")
    total_boites, ecarts = 0, []
    for partie in PARTIES:
        images, y = jeux[partie]
        noms = {Path(p).stem for p in images}
        # une image ne doit pas changer de partie selon la tâche
        assert noms == {n for n, p in parties.items() if p == partie}, f"{partie} : classification ≠ découpage"
        assert noms == {n for n, p in yolo.items() if p == partie}, f"{partie} : classification ≠ jeu YOLO"
        effectifs = Counter(y)
        assert all(effectifs[k] == attendu[partie] for k in range(len(classes))), f"{partie} : effectifs {effectifs}"
        n_boites, sans_boite = _compter_boites(dossier, partie)
        total_boites += n_boites
        print(f"{partie:<6} {len(images):>6}  " + "  ".join(f"{effectifs[k]:>10}" for k in range(len(classes)))
              + f"  {n_boites:>6} {sans_boite:>10}")
        # autre nombre de boîtes = autres annotations, les résultats ne seraient plus comparables
        if partie in config.NEU_BOITES_ATTENDUES and n_boites != config.NEU_BOITES_ATTENDUES[partie]:
            ecarts.append(f"{partie} : {n_boites} boîtes au lieu de {config.NEU_BOITES_ATTENDUES[partie]}")
    print(f"\nTotal : {len(parties)} images, {total_boites} boîtes.")
    print(f"Découpage figé lu dans {config.NEU_DECOUPAGE}.")
    print("Mêmes images par partie en classification, dans le découpage et dans le jeu YOLO : OK.")
    for e in ecarts:
        print(f"ATTENTION, annotations différentes de celles de référence : {e}")
    if not ecarts:
        print("Boîtes de validation et de test conformes aux valeurs attendues : OK.")
    print(f"Jeu YOLO : {dossier / 'config.yaml'}")


if __name__ == "__main__":
    verifier()
