"""Chargement NEU-DET avec le découpage unique du projet, figé dans config.NEU_DECOUPAGE.

C'est le seul endroit du projet qui découpe NEU-DET : classification, détection et défauts rares passent tous
par ici, et sont donc mesurés sur les mêmes images de validation et de test, quelle que soit l'archive
NEU-DET téléchargée.

Lancer `uv run python -m projet.toles.donnees` vérifie le découpage et le jeu YOLO complet.
"""
import json
import shutil
from collections import Counter
from pathlib import Path

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp

PARTIES = ("train", "val", "test")


def parties_neu() -> dict:
    """{nom de l'image sans extension : "train" | "val" | "test"}, lu dans le découpage figé."""
    if not config.NEU_DECOUPAGE.exists():
        # Première création seulement. Le mode "x" refuse d'écraser un fichier existant : une fois versionné,
        # c'est lui qui fait foi, et le recalculer depuis une autre archive donnerait un autre découpage.
        parties = tp.decoupage_neu(n_test_par_classe=config.NEU_N_TEST, n_val_par_classe=config.NEU_N_VAL,
                                   graine=config.NEU_GRAINE)
        with open(config.NEU_DECOUPAGE, "x", encoding="utf-8") as f:
            json.dump(parties, f, indent=1, sort_keys=True)
    return json.loads(config.NEU_DECOUPAGE.read_text(encoding="utf-8"))


def _images_neu(parties: dict) -> dict:
    """{nom : (chemin, classe)} des images de donnees/NEU/, après contrôle qu'elles sont celles du découpage."""
    # tp._neu_images trouve les images et leur classe (indice dans tp.NEU_CLASSES), sans doublons, quelle que
    # soit l'archive. Seul leur ordre dépend de l'archive, et on ne s'en sert pas : tout passe par les noms.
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
    """Chemins des images et classes, par partie : ({"train": (images, y), "val": ..., "test": ...}, classes).

    Les parties viennent du découpage figé, et non de tp.charger_neu, qui redécoupe selon l'ordre des chemins.
    L'entraînement garde toutes ses images (NEU_N_TRAIN par classe) : le classifieur voit ainsi exactement les
    mêmes images que le détecteur. Dans chaque partie, les images sont triées par nom, pour un ordre identique
    d'une archive à l'autre.
    """
    parties = parties_neu()
    images = _images_neu(parties)
    jeux = {}
    for partie in PARTIES:
        noms = sorted(n for n, p in parties.items() if p == partie)
        jeux[partie] = ([images[n][0] for n in noms], [images[n][1] for n in noms])
    return jeux, list(tp.NEU_CLASSES)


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
        # Une liste vide donnerait un entraînement vide, sans doute par erreur (filtre raté en amont).
        if not garder:
            raise ValueError("images_train est vide : aucune image d'entraînement ne serait gardée.")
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
    # voc_vers_yolo ignore sans le dire les images du découpage absentes de l'archive : on le vérifie avant.
    _images_neu(parties_neu())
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
    total_boites, ecarts = 0, []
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
        # Mêmes images mais autres boîtes : les annotations de l'archive diffèrent. Ce n'est pas bloquant pour
        # l'entraînement, mais les mesures de validation et de test ne seraient plus comparables entre nous.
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
