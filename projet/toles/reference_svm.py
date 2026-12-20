"""Référence sans deep learning : SVM sur HOG + LBP + GLCM pour le type, écart au fond (TD 2) pour les boîtes.

Le SVM donne la classe de l'image, les boîtes de la baseline prennent cette classe. Tout est réglé sur la
validation (accuracy pour le SVM, F1 pour la localisation), les coûts sont dans evaluation.py.
À réutiliser : entrainer_retenue(), predire_classes(modele, images), localiser(images, classes).

uv run python -m projet.toles.reference_svm   (--reregler pour refaire les grilles)
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles.donnees import charger_classification, preparer_yolo

TAILLE_MAX_MO = 100  # limite GitHub par fichier versionné

# ==========================================================================
# 1. Descripteurs
# ==========================================================================
# 2 échelles car crazing est plus fin que pitted ou rolled-in scale
LBP_ECHELLES = ((8, 1), (16, 2))  # (P, R)
# moyenne sur les 4 directions : une rayure horizontale ou verticale c'est le même défaut
GLCM_DISTANCES = (1, 3, 5)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPRIETES = ("contrast", "homogeneity", "energy", "correlation")
N_HOG = 1764  # 9 orientations, cellules 16 px, blocs 2 × 2, sur 128 × 128 (comme au TD 1)


def _hog(gris: np.ndarray) -> np.ndarray:
    """HOG repris du TD 1, sans la couleur (NEU est en gris)."""
    petit = cv2.resize(gris, (128, 128), interpolation=cv2.INTER_AREA) / 255
    return hog(petit, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


def _lbp(gris: np.ndarray) -> np.ndarray:
    """Histos LBP uniformes : texture fine, insensible à l'éclairage global."""
    histos = []
    for p, r in LBP_ECHELLES:
        codes = local_binary_pattern(gris, P=p, R=r, method="uniform")
        h, _ = np.histogram(codes, bins=p + 2, range=(0, p + 2))
        histos.append(h / h.sum())
    return np.concatenate(histos)


def _glcm(gris: np.ndarray) -> np.ndarray:
    """4 propriétés GLCM par distance."""
    m = graycomatrix(gris, distances=GLCM_DISTANCES, angles=GLCM_ANGLES, levels=256, symmetric=True, normed=True)
    return np.concatenate([graycoprops(m, prop).mean(axis=1) for prop in GLCM_PROPRIETES])


def descripteurs_image(chemin) -> np.ndarray:
    """[HOG | LBP | GLCM] = 1764 + 28 + 12 valeurs."""
    gris = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    return np.concatenate([_hog(gris), _lbp(gris), _glcm(gris)]).astype(np.float32)


def descripteurs(chemins) -> np.ndarray:
    return np.stack([descripteurs_image(c) for c in chemins])


# le HOG (1764 valeurs) risque d'écraser les 40 de texture dans le RBF, donc on teste les 3 jeux
JEUX_DESCRIPTEURS = {"texture": slice(N_HOG, None), "hog": slice(0, N_HOG), "hog+texture": slice(0, None)}


def descripteurs_train_val() -> dict:
    """Descripteurs train et val (cache si possible). Pas le test exprès."""
    jeux, _ = charger_classification()
    attendus = {p: [Path(c).stem for c in jeux[p][0]] for p in ("train", "val")}
    if config.REF_DESCRIPTEURS.exists():
        f = np.load(config.REF_DESCRIPTEURS)
        # cache fait sur un autre découpage -> erreur
        if all(list(f[f"noms_{p}"]) == attendus[p] for p in attendus):
            return {p: (f[f"X_{p}"], f[f"y_{p}"], attendus[p]) for p in attendus}
        raise ValueError(f"{config.REF_DESCRIPTEURS} ne correspond pas au découpage actuel : le supprimer.")
    debut = time.time()
    sortie = {}
    for p in attendus:
        sortie[p] = (descripteurs(jeux[p][0]), np.asarray(jeux[p][1]), attendus[p])
    duree = time.time() - debut
    n_images = sum(len(t[0]) for t in sortie.values())
    print(f"Descripteurs calculés : {duree:.0f} s ({duree / n_images * 1000:.0f} ms / image)")
    np.savez_compressed(config.REF_DESCRIPTEURS, **{f"{k}_{p}": v for p, t in sortie.items()
                                                    for k, v in zip(("X", "y", "noms"), t)})
    taille_mo = config.REF_DESCRIPTEURS.stat().st_size / 1e6
    if taille_mo >= TAILLE_MAX_MO:
        raise ValueError(f"{config.REF_DESCRIPTEURS} fait {taille_mo:.1f} Mo : trop gros pour être versionné.")
    return sortie


# ==========================================================================
# 2. Classification : SVM réglé sur la validation
# ==========================================================================
# gamma en multiple de 1/dimension pour que la grille veuille dire la même chose pour les 3 jeux
GRILLE_C = (0.1, 1, 10, 100, 1000)
GRILLE_GAMMA = (0.1, 0.3, 1, 3, 10)


def entrainer_svm(jeu: str, c: float, facteur_gamma: float, X, y):
    X = X[:, JEUX_DESCRIPTEURS[jeu]]
    svm = SVC(C=c, kernel="rbf", gamma=facteur_gamma / X.shape[1], random_state=config.REF_GRAINE)
    # scaler dans le pipeline -> appris sur le train seulement
    return make_pipeline(StandardScaler(), svm).fit(X, y)


def predire_svm(modele, jeu: str, X) -> np.ndarray:
    return modele.predict(X[:, JEUX_DESCRIPTEURS[jeu]])


def regler_svm(d: dict) -> dict:
    """Grille sur la validation. Meilleure accuracy, et à égalité le plus simple (moins de descripteurs,
    puis C puis gamma plus petits). Règle fixée avant de regarder."""
    (X_tr, y_tr, _), (X_va, y_va, _) = d["train"], d["val"]
    grille = []
    for jeu in JEUX_DESCRIPTEURS:
        for c in GRILLE_C:
            for g in GRILLE_GAMMA:
                acc = float(np.mean(predire_svm(entrainer_svm(jeu, c, g, X_tr, y_tr), jeu, X_va) == y_va))
                grille.append({"jeu": jeu, "C": c, "gamma_x_dim": g, "accuracy_val": acc})
    dims = {j: X_tr[:, s].shape[1] for j, s in JEUX_DESCRIPTEURS.items()}
    retenu = max(grille, key=lambda r: (r["accuracy_val"], -dims[r["jeu"]], -r["C"], -r["gamma_x_dim"]))
    return {"grille": grille, "retenu": retenu}


def afficher_grille_svm(reglage: dict) -> None:
    for jeu in JEUX_DESCRIPTEURS:
        print(f"  {jeu} : accuracy de validation (lignes C, colonnes gamma × dimension {list(GRILLE_GAMMA)})")
        for c in GRILLE_C:
            accs = [r["accuracy_val"] for r in reglage["grille"] if r["jeu"] == jeu and r["C"] == c]
            print(f"    C = {c:<6} " + "  ".join(f"{a:.3f}" for a in accs))
    r = reglage["retenu"]
    print(f"  Retenu : {r['jeu']}, C = {r['C']}, gamma = {r['gamma_x_dim']} / dimension "
          f"(accuracy de validation {r['accuracy_val']:.3f})")


def afficher_classification(y_vrai, y_pred) -> None:
    """Accuracy + rappel par classe + matrice."""
    print(f"  Accuracy (validation, {len(y_vrai)} images) : {np.mean(y_pred == y_vrai):.3f}")
    mc = confusion_matrix(y_vrai, y_pred, labels=range(len(tp.NEU_CLASSES)))
    for i, classe in enumerate(tp.NEU_CLASSES):
        print(f"  {classe:<16} rappel = {mc[i, i] / mc[i].sum():.3f}  ({mc[i, i]} / {mc[i].sum()})")
    print("  Matrice de confusion (lignes : vraie classe, colonnes : prédite, même ordre) :")
    for i, classe in enumerate(tp.NEU_CLASSES):
        print(f"    {classe:<16} " + " ".join(f"{v:3d}" for v in mc[i]))


# ==========================================================================
# 3. Évaluation des détections (recopié de mon TD 2)
# ==========================================================================
def iou(boite_a, boite_b):
    """IoU de deux boîtes [x1, y1, x2, y2]."""
    x1, y1 = max(boite_a[0], boite_b[0]), max(boite_a[1], boite_b[1])
    x2, y2 = min(boite_a[2], boite_b[2]), min(boite_a[3], boite_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((boite_a[2] - boite_a[0]) * (boite_a[3] - boite_a[1])
             + (boite_b[2] - boite_b[0]) * (boite_b[3] - boite_b[1]) - inter)
    return float(inter / union) if union > 0 else 0.0


def evaluer_detections(predictions, verites, seuil_iou=0.5):
    """Appariement glouton par score : une vérité valide une seule boîte."""
    predictions = sorted(predictions, key=lambda p: p[1], reverse=True)
    associees = [False] * len(verites)
    vp, fp = 0, 0
    for boite, _ in predictions:
        meilleure_iou, meilleure_j = 0.0, -1
        for j, verite in enumerate(verites):
            if not associees[j]:
                v = iou(boite, verite)
                if v > meilleure_iou:
                    meilleure_iou, meilleure_j = v, j
        if meilleure_j >= 0 and meilleure_iou >= seuil_iou:
            vp += 1
            associees[meilleure_j] = True
        else:
            fp += 1
    return {"tp": vp, "fp": fp, "fn": len(verites) - vp}


def compter(predictions, verites, seuil_iou=0.5, par_classe=False) -> dict:
    """tp / fp / fn sur toutes les images. par_classe=True : il faut aussi la bonne classe."""
    cles = tp.NEU_CLASSES if par_classe else ["toutes"]
    total = {c: {"tp": 0, "fp": 0, "fn": 0} for c in cles}
    for preds, verts in zip(predictions, verites):
        for i, c in enumerate(cles):
            p = [(b, s) for b, s, k in preds if not par_classe or k == i]
            v = [b for b, k in verts if not par_classe or k == i]
            r = evaluer_detections(p, v, seuil_iou)
            for m in ("tp", "fp", "fn"):
                total[c][m] += r[m]
    return total


def prf(t: dict) -> tuple:
    p = t["tp"] / (t["tp"] + t["fp"]) if t["tp"] + t["fp"] else 0.0
    r = t["tp"] / (t["tp"] + t["fn"]) if t["tp"] + t["fn"] else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def somme(par_classe: dict) -> dict:
    return {m: sum(t[m] for t in par_classe.values()) for m in ("tp", "fp", "fn")}


# ==========================================================================
# 4. Localisation classique (baseline du TD 2, étape 11)
# ==========================================================================
# grille du TD 2 élargie 2 fois parce que le meilleur tombait au bord
GRILLE_SIGMA = (3, 5, 10, 25, 50)
GRILLE_K = (1.0, 1.5, 2.0, 2.5, 3.0)
GRILLE_AIRE = (50, 150, 400, 800, 1600)
NOYAU_FERMETURE = np.ones((9, 9), np.uint8)


def boites_depuis_masque(masque, aire_min):
    """Une boîte par composante connexe assez grande (TD 2)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    return [[x, y, x + w, y + h] for x, y, w, h, aire in stats[1:] if aire >= aire_min]  # ligne 0 : le fond


def ecart_au_fond(gris: np.ndarray, sigma: float) -> np.ndarray:
    """|image - image floutée| : le flou estime le fond de la tôle."""
    return np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))


def boites_baseline(ecart: np.ndarray, k: float, aire: int) -> list:
    """Seuil moyenne + k*std, fermeture pour recoller les morceaux, puis composantes."""
    masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
    return boites_depuis_masque(cv2.morphologyEx(masque, cv2.MORPH_CLOSE, NOYAU_FERMETURE), aire)


def lire_gris(chemin) -> np.ndarray:
    return cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)


def _localiser_avec(chemins, classes_predites, sigma, k, aire) -> list:
    """(boite, 1.0, classe SVM). Pas de score de confiance -> pas de mAP, juste P / R / F1."""
    return [[(b, 1.0, c) for b in boites_baseline(ecart_au_fond(lire_gris(ch), sigma), k, aire)]
            for ch, c in zip(chemins, classes_predites)]


def regler_localisation(chemins, verites) -> dict:
    """Grille sigma x k x aire au meilleur F1 (IoU 0.5, sans la classe qui vient du SVM)."""
    gris = [lire_gris(c) for c in chemins]
    grille = []
    for sigma in GRILLE_SIGMA:
        ecarts = [ecart_au_fond(g, sigma) for g in gris]  # une fois par sigma
        for k in GRILLE_K:
            for aire in GRILLE_AIRE:
                preds = [[(b, 1.0, 0) for b in boites_baseline(e, k, aire)] for e in ecarts]
                p, r, f1 = prf(compter(preds, verites)["toutes"])
                grille.append({"sigma": sigma, "k": k, "aire": aire, "precision": p, "rappel": r, "f1": f1})
    return {"grille": grille, "retenu": max(grille, key=lambda g: g["f1"])}


def afficher_grille_localisation(reglage: dict) -> None:
    print(f"  F1 de validation (IoU 0.5, sans la classe) ; lignes sigma / k, colonnes aire minimale {list(GRILLE_AIRE)}")
    for sigma in GRILLE_SIGMA:
        for k in GRILLE_K:
            f1s = [g["f1"] for g in reglage["grille"] if g["sigma"] == sigma and g["k"] == k]
            print(f"    sigma {sigma:>2}, k {k} : " + "  ".join(f"{f:.3f}" for f in f1s))
    r = reglage["retenu"]
    print(f"  Retenu : sigma = {r['sigma']}, k = {r['k']}, aire = {r['aire']} px "
          f"(précision {r['precision']:.3f}, rappel {r['rappel']:.3f}, F1 {r['f1']:.3f})")


# ==========================================================================
# 5. Référence retenue (utilisée par evaluation.py et test_final.py)
# ==========================================================================
def charger_reglages() -> dict:
    if not config.REF_REGLAGES.exists():
        raise FileNotFoundError(f"{config.REF_REGLAGES} absent : lancer d'abord "
                                "`uv run python -m projet.toles.reference_svm`.")
    return json.loads(config.REF_REGLAGES.read_text(encoding="utf-8"))


def entrainer_retenue():
    """Réentraîne le SVM retenu (< 1 s, déterministe), pas besoin de pickle."""
    r = charger_reglages()["svm"]["retenu"]
    X, y, _ = descripteurs_train_val()["train"]
    return entrainer_svm(r["jeu"], r["C"], r["gamma_x_dim"], X, y)


def predire_classes(modele, images) -> np.ndarray:
    """Descripteurs recalculés depuis les images (comme pour le test)."""
    jeu = charger_reglages()["svm"]["retenu"]["jeu"]
    return predire_svm(modele, jeu, descripteurs(images))


def localiser(images, classes) -> list:
    r = charger_reglages()["localisation"]["retenu"]
    return _localiser_avec(images, classes, r["sigma"], r["k"], r["aire"])


# ==========================================================================
# 6. YOLO avec la même mesure
# ==========================================================================
GRILLE_CONF = [round(0.05 * i, 2) for i in range(1, 20)]  # comme au TD 2


def predictions_yolo_val(chemins) -> list:
    """yolo_complet.pt à conf 0.01, NMS agnostique (sinon 2 classes sur un défaut = fausse alerte)."""
    modele = tp.charger_yolo(str(config.MODELES / "yolo_complet.pt"))
    brutes = tp.predictions_yolo(modele, chemins, conf=0.01, taille=416, agnostique=True)
    return [[(list(b), float(s), int(c)) for b, s, c in zip(*r)] for r in brutes]


def garder(predictions, seuil) -> list:
    return [[p for p in preds if p[1] >= seuil] for preds in predictions]


def regler_seuil_yolo(predictions, verites) -> dict:
    """Meilleur F1, même règle que pour la référence (le seuil par les coûts est dans evaluation.py)."""
    grille = []
    for s in GRILLE_CONF:
        p, r, f1 = prf(compter(garder(predictions, s), verites)["toutes"])
        grille.append({"conf": s, "precision": p, "rappel": r, "f1": f1})
    return {"grille": grille, "retenu": max(grille, key=lambda g: g["f1"])}


# ==========================================================================
# 7. Réglages (cache JSON) et comparaison
# ==========================================================================
def verites_val():
    dossier = preparer_yolo("complet").parent
    chemins = tp.lister_images(dossier, "val")
    verites = []
    for c in chemins:
        boites, classes = tp.lire_annotations(c)
        verites.append([(list(b), int(k)) for b, k in zip(boites, classes)])
    return chemins, verites


def regler_tout(d, chemins, verites, preds_yolo) -> dict:
    debut = time.time()
    reglages = {"svm": regler_svm(d), "localisation": regler_localisation(chemins, verites),
                "yolo_seuil": regler_seuil_yolo(preds_yolo, verites)}
    print(f"Grilles de réglage calculées en {time.time() - debut:.0f} s.")
    config.REF_REGLAGES.write_text(json.dumps(reglages, indent=1), encoding="utf-8")
    return reglages


def ligne_tableau(nom, t) -> str:
    p, r, f1 = prf(t)
    return f"  {nom:<34} {p:9.3f} {r:7.3f} {f1:6.3f}   ({t['tp']} VP, {t['fp']} FA, {t['fn']} oublis)"


def comparer(pred_ref, pred_yolo, verites) -> dict:
    resultats = {}
    for nom, preds in (("Référence", pred_ref), ("YOLO", pred_yolo)):
        resultats[nom] = {"par_classe": compter(preds, verites, 0.5, par_classe=True),
                          "toutes_05": compter(preds, verites, 0.5)["toutes"],
                          "toutes_03": compter(preds, verites, 0.3)["toutes"]}
    print(f"  {'':<34} {'précision':>9} {'rappel':>7} {'F1':>6}")
    print("  Par classe (IoU >= 0.5 ET bonne classe) :")
    for c in tp.NEU_CLASSES:
        for nom in resultats:
            print(ligne_tableau(f"  {c} - {nom}", resultats[nom]["par_classe"][c]))
    print("  Toutes classes, classe exigée (somme des classes), IoU 0.5 :")
    for nom in resultats:
        print(ligne_tableau(f"  {nom}", somme(resultats[nom]["par_classe"])))
    print("  Sans tenir compte de la classe (comme au TD 2), IoU 0.5 :")
    for nom in resultats:
        print(ligne_tableau(f"  {nom}", resultats[nom]["toutes_05"]))
    print("  Sans tenir compte de la classe, IoU 0.3 (critère assoupli du TD 2, réglages choisis à 0.5) :")
    for nom in resultats:
        print(ligne_tableau(f"  {nom}", resultats[nom]["toutes_03"]))
    return resultats


def main(reregler: bool = False) -> None:
    debut = time.time()
    d = descripteurs_train_val()
    chemins, verites = verites_val()
    preds_yolo = predictions_yolo_val(chemins)
    reglages = regler_tout(d, chemins, verites, preds_yolo) if reregler or not config.REF_REGLAGES.exists() \
        else charger_reglages()

    # on repasse par les fonctions de test_final.py : elles doivent redonner les chiffres du réglage
    print("\n1. Classification : SVM, grille sur la validation")
    afficher_grille_svm(reglages["svm"])
    modele = entrainer_retenue()
    y_pred = predire_classes(modele, chemins)
    y_vrai = np.asarray([dict(zip(d["val"][2], d["val"][1]))[c.stem] for c in chemins])
    afficher_classification(y_vrai, y_pred)
    if abs(float(np.mean(y_pred == y_vrai)) - reglages["svm"]["retenu"]["accuracy_val"]) > 1e-9:
        raise ValueError("predire_classes ne redonne pas l'accuracy du réglage : descripteurs ou cache incohérents.")

    print("\n2. Localisation classique : grille sur la validation")
    afficher_grille_localisation(reglages["localisation"])
    pred_ref = localiser(chemins, y_pred)
    if abs(prf(compter(pred_ref, verites)["toutes"])[2] - reglages["localisation"]["retenu"]["f1"]) > 1e-9:
        raise ValueError("localiser ne redonne pas le F1 du réglage.")

    seuil = reglages["yolo_seuil"]["retenu"]
    print(f"\n3. YOLO (yolo_complet.pt, 416 px) : seuil de confiance {seuil['conf']} "
          f"(meilleur F1 de validation sans la classe, IoU 0.5 : {seuil['f1']:.3f})")
    print(f"\nComparaison sur la validation ({len(chemins)} images, {sum(map(len, verites))} défauts annotés) :")
    comparer(pred_ref, garder(preds_yolo, seuil["conf"]), verites)
    print(f"\nDurée totale : {time.time() - debut:.0f} s")


if __name__ == "__main__":
    main(reregler="--reregler" in sys.argv)
