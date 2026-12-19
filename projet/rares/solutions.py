"""Solutions au défaut rare pour le détecteur : suréchantillonnage, augmentation ciblée, copy-paste.

Chaque solution part du jeu « réduit naïf » d'une graine (rares/reduction.py : 15 images scratches, toutes les
images des autres classes) et AJOUTE des images à l'entraînement seulement. La validation et le test sont copiés
tels quels depuis le jeu réduit : ils restent ceux du découpage commun.

Comparaison équitable : les trois solutions amènent la classe rare au même nombre d'images d'entraînement
(N_RARE × FACTEUR = 15 × 12 = 180, comme chaque autre classe). Elles ne diffèrent que par ce que sont ces images :
- surech    : les 15 images répétées 12 fois (rééquilibre sans rien inventer) ;
- augm      : les 15 images + 11 versions transformées de chacune (symétries et variations photométriques) ;
- copypaste : les 15 images + 165 images d'autres classes sur lesquelles on colle un défaut des 15 images.
Rien n'est tiré hors des 15 images rares et des images d'entraînement des autres classes.

Le réglage (facteur 12, transformations) est fixé à l'avance et non cherché sur la validation : avec environ
25 min de GPU par entraînement et 3 graines, une recherche de réglage coûterait trop. C'est une limite à dire.

Lancer `uv run python -m projet.rares.solutions` écrit les 9 jeux (3 solutions × 3 graines), les vérifie et
enregistre des aperçus dans projet/sorties/.
"""
import json
import shutil

import numpy as np
from PIL import Image, ImageFilter

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.rares.reduction import CLASSE_RARE, GRAINES, N_RARE, nom_variante, preparer_base, tirer_rares

SOLUTIONS = ("surech", "augm", "copypaste")
FACTEUR = 12  # 15 × 12 = 180 images de la classe rare, autant que chaque autre classe à l'entraînement
K_RARE = tp.NEU_CLASSES.index(CLASSE_RARE)
# Changer la façon de construire les jeux doit changer leur fiche, pour qu'un ancien jeu ne soit pas réutilisé.
VERSION = 2


# --------------------------------------------------------------------------
# Lecture, écriture et transformations d'une image annotée
# --------------------------------------------------------------------------
def _lire(image):
    """(image RGB uint8 (H, W, 3), boîtes (n, 4) en pixels [x1, y1, x2, y2], classes (n,))."""
    boites, classes = tp.lire_annotations(image)
    return np.asarray(Image.open(image).convert("RGB")), boites.astype(float), classes.astype(int)


def _ecrire(dossier, nom, img, boites, classes):
    """Image et étiquettes YOLO (classe cx cy w h, normalisés) dans la partie train du jeu."""
    h, w = img.shape[:2]
    Image.fromarray(img).save(dossier / "images" / "train" / f"{nom}.jpg", quality=95)
    lignes = []
    for (x1, y1, x2, y2), k in zip(np.clip(boites, 0, [w, h, w, h]), classes):
        lignes.append(f"{k} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    (dossier / "labels" / "train" / f"{nom}.txt").write_text("\n".join(lignes))


def _symetrie(img, boites, mode: str):
    """Symétrie horizontale (h), verticale (v) ou les deux (hv = rotation de 180°), boîtes comprises.

    Pas de rotation de 90° : les rayures suivent en général le sens du laminage, et les tourner créerait des
    défauts d'une orientation qu'on ne voit pas sur la ligne.
    """
    h, w = img.shape[:2]
    b = boites.copy()
    if "h" in mode:
        img, b[:, [0, 2]] = img[:, ::-1], w - boites[:, [2, 0]]
    if "v" in mode:
        img, b[:, [1, 3]] = img[::-1], h - b[:, [3, 1]]
    return np.ascontiguousarray(img), b


def _photometrie(img, rng):
    """Une variation d'éclairage ou de capteur plausible : gamma, contraste, bruit ou léger flou."""
    x = img.astype(float)
    choix = rng.integers(4)
    if choix == 0:    # éclairage plus ou moins fort
        x = 255 * (x / 255) ** rng.uniform(0.7, 1.4)
    elif choix == 1:  # contraste autour de la moyenne
        x = x.mean() + rng.uniform(0.7, 1.3) * (x - x.mean())
    elif choix == 2:  # bruit du capteur
        x = x + rng.normal(0, rng.uniform(3, 8), x.shape[:2])[..., None]
    else:             # léger défaut de mise au point
        x = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.0)))).astype(float)
    return np.clip(x, 0, 255).astype(np.uint8)


FLOU_FOND = 10  # écart-type (px) du flou qui sépare l'éclairage lent d'une image du détail de la rayure


def _flou(img):
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(FLOU_FOND))).astype(float)


def _coller(fond, flou_fond, boites_fond, morceau, flou_morceau, rng, essais: int = 50):
    """Colle morceau à un endroit qui ne recouvre pas les défauts du fond ; renvoie (image, boîte) ou None.

    On ne colle que le détail du morceau (morceau - son éclairage flouté), posé sur l'éclairage flouté de la zone
    d'arrivée, avec des bords fondus sur 3 px. Coller le rectangle brut laissait un cadre plus clair ou plus
    sombre : le modèle aurait pu apprendre à reconnaître un rectangle collé plutôt qu'une rayure.
    """
    H, W = fond.shape[:2]
    h, w = morceau.shape[:2]
    if h > H or w > W:
        return None
    for _ in range(essais):
        x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        # Au plus 10 % du morceau sur un défaut existant : on ajoute un défaut, on n'en cache pas un autre.
        ix = np.clip(np.minimum(x + w, boites_fond[:, 2]) - np.maximum(x, boites_fond[:, 0]), 0, None)
        iy = np.clip(np.minimum(y + h, boites_fond[:, 3]) - np.maximum(y, boites_fond[:, 1]), 0, None)
        if len(boites_fond) and (ix * iy).max() > 0.1 * w * h:
            continue
        zone = fond[y:y + h, x:x + w].astype(float)
        m = flou_fond[y:y + h, x:x + w] + (morceau.astype(float) - flou_morceau)
        bord = np.minimum.outer(np.minimum(np.arange(h), np.arange(h)[::-1]),
                                np.minimum(np.arange(w), np.arange(w)[::-1]))
        alpha = np.clip((bord + 1) / 3, 0, 1)[..., None]
        sortie = fond.copy()
        sortie[y:y + h, x:x + w] = np.clip(alpha * m + (1 - alpha) * zone, 0, 255).astype(np.uint8)
        return sortie, np.array([x, y, x + w, y + h], dtype=float)
    return None


# --------------------------------------------------------------------------
# Construction des jeux
# --------------------------------------------------------------------------
def _ajouter(dossier, solution: str, graine: int) -> list[dict]:
    """Ajoute les images de la solution dans dossier/…/train ; renvoie la liste de ce qui a été ajouté."""
    rng = np.random.default_rng([graine, SOLUTIONS.index(solution)])
    train = dossier / "images" / "train"
    rares = [train / f"{n}.jpg" for n in tirer_rares(graine)]
    ajouts = []

    if solution == "surech":
        for image in rares:
            for r in range(1, FACTEUR):
                nom = f"{image.stem}__copie{r:02d}"
                shutil.copy(image, train / f"{nom}.jpg")
                shutil.copy(dossier / "labels" / "train" / f"{image.stem}.txt", dossier / "labels" / "train" / f"{nom}.txt")
                ajouts.append({"nom": nom, "source": image.stem})

    elif solution == "augm":
        for image in rares:
            img, boites, classes = _lire(image)
            for r in range(1, FACTEUR):
                # Chaque version : une symétrie (ou aucune) et toujours une variation photométrique, pour qu'aucune
                # ne soit une simple copie de l'original.
                mode = ("", "h", "v", "hv")[r % 4]
                i2, b2 = _symetrie(img, boites, mode)
                i2 = _photometrie(i2, rng)
                nom = f"{image.stem}__augm{r:02d}"
                _ecrire(dossier, nom, i2, b2, classes)
                ajouts.append({"nom": nom, "source": image.stem, "symetrie": mode or "aucune"})

    elif solution == "copypaste":
        # Les morceaux collés : chaque boîte de la classe rare des 15 images, avec l'éclairage flouté de l'image
        # entière à cet endroit (flouter l'image entière évite les effets de bord d'un flou sur le seul morceau).
        morceaux = []
        for image in rares:
            img, boites, classes = _lire(image)
            flou = _flou(img)
            for (x1, y1, x2, y2), k in zip(boites.round().astype(int), classes):
                if k == K_RARE and x2 - x1 >= 4 and y2 - y1 >= 4:
                    morceaux.append((image.stem, img[y1:y2, x1:x2], flou[y1:y2, x1:x2]))
        # Les fonds : images d'entraînement des autres classes, jamais de validation ou de test.
        fonds = sorted(p for p in tp.lister_images(dossier, "train")
                       if not p.stem.startswith(CLASSE_RARE) and "__" not in p.stem)
        n_voulu, tentatives = N_RARE * (FACTEUR - 1), 0
        while len(ajouts) < n_voulu:
            tentatives += 1
            if tentatives > 20 * n_voulu:
                raise RuntimeError(f"copy-paste : seulement {len(ajouts)} collages réussis sur {n_voulu} voulus.")
            fond = fonds[rng.integers(len(fonds))]
            source, morceau, flou_morceau = morceaux[rng.integers(len(morceaux))]
            img, boites, classes = _lire(fond)
            # Le morceau peut être retourné : une rayure retournée reste une rayure plausible.
            mode = ("", "h", "v", "hv")[rng.integers(4)]
            if "h" in mode:
                morceau, flou_morceau = morceau[:, ::-1], flou_morceau[:, ::-1]
            if "v" in mode:
                morceau, flou_morceau = morceau[::-1], flou_morceau[::-1]
            colle = _coller(img, _flou(img), boites, morceau, flou_morceau, rng)
            if colle is None:
                continue  # morceau trop grand pour ce fond : on tire une autre paire
            img2, boite = colle
            nom = f"{fond.stem}__colle{len(ajouts):03d}"
            _ecrire(dossier, nom, img2, np.vstack([boites, boite[None]]), np.r_[classes, K_RARE])
            ajouts.append({"nom": nom, "fond": fond.stem, "source": source, "symetrie": mode or "aucune"})
    else:
        raise ValueError(f"Solution inconnue : {solution!r} (attendu : {SOLUTIONS}).")
    return ajouts


def preparer_solution(graine: int, solution: str):
    """Écrit (ou réutilise) le jeu YOLO de la solution pour cette graine ; renvoie le chemin de son config.yaml."""
    base = preparer_base(graine).parent
    nom = nom_variante(graine, solution)
    dossier = config.CACHE_DONNEES / "neu_yolo" / nom
    attendu = {"solution": solution, "graine": graine, "base": base.name, "rares": tirer_rares(graine),
               "facteur": FACTEUR, "version": VERSION}
    if (dossier / "config.yaml").exists():
        # Même garde-fou que preparer_yolo : un jeu existant n'est réutilisé que s'il a été fait de la même façon.
        lu = json.loads((dossier / "variante.json").read_text(encoding="utf-8"))
        if {k: lu.get(k) for k in attendu} != attendu:
            raise ValueError(f"{dossier} existe déjà, construit autrement : le supprimer ou changer VERSION.")
        return dossier / "config.yaml"

    # Construction dans un dossier temporaire, renommé à la fin : un jeu interrompu n'est jamais réutilisé.
    tmp = dossier.with_name(nom + ".en_cours")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(dossier, ignore_errors=True)
    shutil.copytree(base, tmp, ignore=shutil.ignore_patterns("config.yaml", "*.cache"))
    ajouts = _ajouter(tmp, solution, graine)
    (tmp / "variante.json").write_text(json.dumps(attendu | {"ajouts": ajouts}, indent=1), encoding="utf-8")
    tp._ecrire_config_yolo(tmp / "config.yaml", dossier, tp.NEU_CLASSES)  # chemin final, pas le temporaire
    tmp.rename(dossier)
    return dossier / "config.yaml"


# --------------------------------------------------------------------------
# Vérification
# --------------------------------------------------------------------------
def _boites_par_classe(dossier, partie):
    n = np.zeros(len(tp.NEU_CLASSES), int)
    for image in tp.lister_images(dossier, partie):
        np.add.at(n, tp.lire_annotations(image)[1].astype(int), 1)
    return n


def apercu(graine: int, solution: str, n: int = 8):
    """Grille de n images ajoutées, avec leurs boîtes de la classe rare en rouge : projet/sorties/<variante>.png."""
    from PIL import ImageDraw

    dossier = preparer_solution(graine, solution).parent
    ajouts = json.loads((dossier / "variante.json").read_text(encoding="utf-8"))["ajouts"][:n]
    grille = Image.new("RGB", (200 * len(ajouts), 200), "white")
    for i, a in enumerate(ajouts):
        image = dossier / "images" / "train" / f"{a['nom']}.jpg"
        vignette = Image.open(image).convert("RGB")
        dessin = ImageDraw.Draw(vignette)
        for b, k in zip(*tp.lire_annotations(image)):
            if int(k) == K_RARE:
                dessin.rectangle(list(map(float, b)), outline="red", width=2)
        grille.paste(vignette.resize((200, 200)), (200 * i, 0))
    sortie = config.SORTIES / f"{nom_variante(graine, solution)}.png"
    grille.save(sortie)
    return sortie


def verifier() -> None:
    """Pour chaque graine et solution : effectifs, boîtes de la classe rare, validation et test inchangés."""
    print(f"{'variante':<26} {'train':>6} {'images ' + CLASSE_RARE:>18} {'boîtes ' + CLASSE_RARE:>18}  val/test")
    for graine in GRAINES:
        base = preparer_base(graine).parent
        n_base = _boites_par_classe(base, "train")[K_RARE]
        print(f"{base.name:<26} {len(tp.lister_images(base, 'train')):>6} {N_RARE:>18} {n_base:>18}")
        for solution in SOLUTIONS:
            dossier = preparer_solution(graine, solution).parent
            for partie in ("val", "test"):
                a = [p.name for p in tp.lister_images(base, partie)]
                b = [p.name for p in tp.lister_images(dossier, partie)]
                assert a == b, f"{dossier.name} : {partie} différent du jeu réduit"
            noms = {p.stem for p in tp.lister_images(dossier, "train")}
            ajouts = json.loads((dossier / "variante.json").read_text(encoding="utf-8"))["ajouts"]
            assert {p.stem for p in tp.lister_images(base, "train")} | {a["nom"] for a in ajouts} == noms
            assert len(ajouts) == N_RARE * (FACTEUR - 1), f"{dossier.name} : {len(ajouts)} images ajoutées"
            n_rare = _boites_par_classe(dossier, "train")[K_RARE]
            print(f"{dossier.name:<26} {len(noms):>6} {N_RARE + len(ajouts):>18} {n_rare:>18}  inchangés")
    print("Validation et test identiques au jeu réduit, images ajoutées à l'entraînement seulement : OK.")


if __name__ == "__main__":
    verifier()
    for s in SOLUTIONS:
        print("Aperçu :", apercu(0, s))
