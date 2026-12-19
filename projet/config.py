"""Paramètres communs, figés à la réunion de cadrage.

À remplir ensemble (propriétaire : P3) :
- chemins (donnees/, projet/modeles, projet/cache, projet/sorties)
- graines aléatoires
- HYPOTHÈSES DE COÛT écrites et justifiées (défaut manqué, fausse alerte, panne non vue...)
- liste des expériences SKAB en entraînement / validation / test

Ce module doit être importé avant `import tp_utils as tp` : c'est lui qui rend outils/ importable.
"""
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
PROJET = Path(__file__).resolve().parent
RACINE = PROJET.parent

# tp_utils.py est dans outils/, qui n'est pas un package : on l'ajoute au chemin une seule fois, ici, pour que
# tous les modules de projet/ fassent simplement `import tp_utils as tp` (lancés avec `python -m projet.…`).
if str(RACINE / "outils") not in sys.path:
    sys.path.insert(0, str(RACINE / "outils"))

# Sauvegardes du projet (poids retenus, calculs longs, résultats régénérés), séparées de celles des TD.
MODELES = PROJET / "modeles"
CACHE = PROJET / "cache"
SORTIES = PROJET / "sorties"
for _d in (MODELES, CACHE, SORTIES):
    _d.mkdir(exist_ok=True)

DONNEES = RACINE / "donnees"
# Même dossier que celui que parcourt tp.charger_neu : classification et détection lisent les mêmes fichiers.
NEU_DOSSIER = DONNEES / "NEU"
# Copies de données (jeux YOLO) : régénérables et volumineuses, elles vont dans le cache/ racine, non versionné,
# et jamais dans projet/.
CACHE_DONNEES = RACINE / "cache"

# --------------------------------------------------------------------------
# NEU-DET : un seul découpage pour tout le projet, généré une fois avec tp.decoupage_neu et ces paramètres
# --------------------------------------------------------------------------
# Découpage figé : tp.decoupage_neu tire les images dans l'ordre de leurs chemins complets, et cet ordre dépend
# de la façon dont l'archive Kaggle est rangée (train/images/<classe>/ chez l'un, IMAGES/ à plat chez l'autre).
# Deux archives donnent donc deux découpages, et nos poids sauvegardés seraient évalués, chez le correcteur, sur
# des images vues à l'entraînement. Le découpage est donc écrit une seule fois dans ce fichier versionné
# ({nom d'image sans extension : partie}), que tout le projet relit au lieu de le recalculer.
NEU_DECOUPAGE = CACHE / "decoupage_neu.json"
# Boîtes attendues en validation et en test avec le découpage figé, mesurées sur l'archive d'Adem
# (train/ + validation/). Un écart signale des annotations différentes : les mesures ne seraient plus comparables.
NEU_BOITES_ATTENDUES = {"val": 274, "test": 1427}
# 100 images de test par classe (600 au total) : un rappel par classe se lit alors à 1 point près par image,
# assez fin pour comparer les méthodes classe par classe. C'est aussi la valeur par défaut des TD.
NEU_N_TEST = 100
# 20 images de validation par classe (120 au total) : assez pour régler hyperparamètres et seuils sans trop
# retirer à l'entraînement. Valeur par défaut de tp.decoupage_neu.
NEU_N_VAL = 20
# 180 = 300 - 100 - 20 : toutes les images restantes de chaque classe vont en entraînement, pour le classifieur
# comme pour le détecteur (et non les 30 par classe que charger_neu prend par défaut). Sert de contrôle dans
# toles/donnees.verifier().
NEU_N_TRAIN = 180
# Graine du tirage, fixée avant tout résultat (valeur par défaut des TD) et jamais changée ensuite : changer
# de graine pour « un meilleur test » serait un réglage sur le test.
NEU_GRAINE = 0

# --------------------------------------------------------------------------
# Détecteur YOLO (toles/detecteur.py)
# --------------------------------------------------------------------------
# Point de départ de tout entraînement : les poids COCO officiels (comme au TD 2), jamais un modèle déjà entraîné
# sur NEU, qui aurait pu voir des images de validation ou de test d'une autre variante.
YOLO_BASE = "yolov8n.pt"
# Graine des entraînements YOLO (les défauts rares en font varier d'autres pour mesurer la dispersion).
YOLO_GRAINE = 0
# Dossiers de travail d'Ultralytics (runs/) : régénérables, donc dans le cache/ racine non versionné.
YOLO_RUNS = CACHE_DONNEES / "yolo_runs"
# Résultats de validation de chaque essai YOLO (quelques Ko, versionnés) : les chiffres du journal se recalculent
# depuis le dépôt sans refaire d'entraînement de 30 min.
ESSAIS_YOLO = CACHE / "essais_yolo"

# --------------------------------------------------------------------------
# Coûts des tôles et du défaut rare (seuils des parties 1 et 2, avec couts.py), validés à trois le 19/12/2026 (#1)
# --------------------------------------------------------------------------
# Comptés par TÔLE : une erreur = une tôle mal triée. Ordres de grandeur, à discuter dans le rapport.
# - Tôle défectueuse livrée : retour client, remplacement, transport, pénalité possible. Environ 500 €.
TOLES_COUT_DEFAUT_LIVRE = 500
# - Fausse alerte : la tôle saine est mise de côté et revue par un opérateur (quelques minutes). Environ 5 €.
TOLES_COUT_FAUSSE_ALERTE = 5
# - Défaut vu mais classé dans un autre type : la tôle est bien écartée, mais orientée vers le mauvais traitement
#   (reprise, déclassement) et l'analyse des causes en usine est faussée. Environ 50 €.
TOLES_COUT_CONFUSION = 50
# - Défaut rare (scratches) livré : plus cher qu'un défaut courant, car les opérateurs le connaissent moins, il passe
#   donc plus souvent jusqu'au client, et sa découverte peut faire refuser le lot entier. Environ 2 000 €.
RARES_COUT_DEFAUT_LIVRE = 2_000

# --------------------------------------------------------------------------
# Référence sans deep learning des tôles (toles/reference_svm.py)
# --------------------------------------------------------------------------
# Descripteurs HOG / LBP / GLCM de l'entraînement et de la validation (jamais du test : seul test_final.py le lit).
REF_DESCRIPTEURS = CACHE / "reference_descripteurs.npz"
# Grilles de réglage (SVM, localisation, seuil de YOLO) et réglages retenus sur la validation.
REF_REGLAGES = CACHE / "reference_svm.json"
# Graine du SVM : SVC sans probability=True est déterministe, elle n'est là que par prudence.
REF_GRAINE = 0

# --------------------------------------------------------------------------
# Pompes SKAB (pompes/)
# --------------------------------------------------------------------------
# Graine des modèles des pompes (Isolation Forest, autoencodeurs), fixée avant tout résultat et jamais changée
# ensuite. Le découpage SKAB, lui, n'a pas de hasard : il est écrit à la main dans pompes/donnees.py.
POMPES_GRAINE = 0
# Coûts des pompes, comptés par ÉVÉNEMENT (et non par seconde : une anomalie dure 6 à 7 minutes dans SKAB, la
# compter seconde par seconde la ferait valoir 400 pannes). Valeurs validées à trois le 19/12/2026 (#1).
# - Panne non vue : une anomalie entière passe sans alerte. La pompe finit par casser : réparation ou remplacement,
#   arrêt de la ligne qu'elle alimente, intervention en urgence. Ordre de grandeur retenu : 10 000 €.
# - Intervention inutile : une alerte en fonctionnement normal. Un technicien se déplace, contrôle la pompe (environ
#   1 h, arrêt court compris) et ne trouve rien. Ordre de grandeur retenu : 300 €.
# Le rapport (environ 33) est ce qui compte pour le seuil ; evaluation.py montre aussi ce que donneraient 10, 50
# et 200.
POMPES_COUT_PANNE = 10_000
POMPES_COUT_FAUSSE_ALERTE = 300
