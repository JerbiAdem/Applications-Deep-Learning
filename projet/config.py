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
# NEU-DET : un seul découpage pour tout le projet (tp.decoupage_neu avec ces paramètres)
# --------------------------------------------------------------------------
# 100 images de test par classe (600 au total) : un rappel par classe se lit alors à 1 point près par image,
# assez fin pour comparer les méthodes classe par classe. C'est aussi la valeur par défaut des TD.
NEU_N_TEST = 100
# 20 images de validation par classe (120 au total) : assez pour régler hyperparamètres et seuils sans trop
# retirer à l'entraînement. Valeur par défaut de tp.decoupage_neu.
NEU_N_VAL = 20
# 180 = 300 - 100 - 20 : toutes les images restantes de chaque classe. Le classifieur s'entraîne ainsi sur
# exactement les mêmes images que le détecteur (voc_vers_yolo met tout le reste en entraînement), et non sur
# les 30 par classe que charger_neu prend par défaut.
NEU_N_TRAIN = 180
# Graine du tirage, fixée avant tout résultat (valeur par défaut des TD) et jamais changée ensuite : changer
# de graine pour « un meilleur test » serait un réglage sur le test.
NEU_GRAINE = 0
