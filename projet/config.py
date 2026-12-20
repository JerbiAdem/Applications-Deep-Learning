"""Paramètres communs : chemins, graines, découpage NEU et coûts.

À importer avant tp_utils (c'est ici qu'on ajoute outils/ au chemin).
"""
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
PROJET = Path(__file__).resolve().parent
RACINE = PROJET.parent

# outils/ n'est pas un package, on l'ajoute au chemin une fois ici
if str(RACINE / "outils") not in sys.path:
    sys.path.insert(0, str(RACINE / "outils"))

MODELES = PROJET / "modeles"  # poids retenus (versionnés)
CACHE = PROJET / "cache"  # calculs longs (versionnés)
SORTIES = PROJET / "sorties"  # résultats régénérés à chaque lancement
for _d in (MODELES, CACHE, SORTIES):
    _d.mkdir(exist_ok=True)

DONNEES = RACINE / "donnees"
NEU_DOSSIER = DONNEES / "NEU"  # même dossier que tp.charger_neu
CACHE_DONNEES = RACINE / "cache"  # jeux YOLO, gros et régénérables : pas versionnés

# --------------------------------------------------------------------------
# NEU-DET : un seul découpage pour tout le projet
# --------------------------------------------------------------------------
# tp.decoupage_neu dépend de l'archive, donc on a sauvegardé le découpage une fois ici
NEU_DECOUPAGE = CACHE / "decoupage_neu.json"
# nombre de boîtes attendu : si ça change, l'archive n'a pas les mêmes annotations
NEU_BOITES_ATTENDUES = {"val": 274, "test": 1427}
NEU_N_TEST = 100  # par classe (600 en tout), valeur des TD
NEU_N_VAL = 20  # par classe (120 en tout)
NEU_N_TRAIN = 180  # = 300 - 100 - 20, tout le reste va en entraînement
NEU_GRAINE = 0  # fixée au début, jamais changée

# --------------------------------------------------------------------------
# YOLO (toles/detecteur.py)
# --------------------------------------------------------------------------
YOLO_BASE = "yolov8n.pt"  # on part toujours des poids COCO, comme au TD 2
YOLO_GRAINE = 0
YOLO_RUNS = CACHE_DONNEES / "yolo_runs"  # dossiers runs/ d'Ultralytics
ESSAIS_YOLO = CACHE / "essais_yolo"  # résultats de validation de chaque essai (petits JSON)

# --------------------------------------------------------------------------
# Coûts des tôles et du défaut rare, par tôle (#1)
# --------------------------------------------------------------------------
TOLES_COUT_DEFAUT_LIVRE = 500  # retour client, remplacement, transport
TOLES_COUT_FAUSSE_ALERTE = 5  # un opérateur revoit la zone quelques minutes
TOLES_COUT_CONFUSION = 50  # tôle écartée mais mauvais traitement, analyse des causes faussée
RARES_COUT_DEFAUT_LIVRE = 2_000  # défaut mal connu, passe plus souvent, peut faire refuser le lot

# --------------------------------------------------------------------------
# Référence sans deep learning des tôles (toles/reference_svm.py)
# --------------------------------------------------------------------------
REF_DESCRIPTEURS = CACHE / "reference_descripteurs.npz"  # HOG / LBP / GLCM de train et val (pas du test)
REF_REGLAGES = CACHE / "reference_svm.json"  # grilles et réglages retenus sur la validation
REF_GRAINE = 0

# --------------------------------------------------------------------------
# Pompes SKAB (pompes/)
# --------------------------------------------------------------------------
POMPES_GRAINE = 0
# coûts par événement et pas par seconde (une anomalie dure 6-7 min)
# panne non vue = réparation + arrêt de ligne, fausse alerte = un technicien se déplace pour rien
POMPES_COUT_PANNE = 10_000
POMPES_COUT_FAUSSE_ALERTE = 300
