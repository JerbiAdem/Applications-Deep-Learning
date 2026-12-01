# Projet Usine 4.0 — Applications du Deep Learning (ING3 IA, CY Tech)

> Brouillon d'organisation pour le groupe. Les sections marquées **À COMPLÉTER** doivent être
> réécrites avec nos mots avant le rendu (ce README est noté).

## Membres

| Rôle | Membre | GitHub | Partie |
|---|---|---|---|
| P1 | Adem (nom à compléter) | JerbiAdem | Inspection des tôles (NEU-DET) |
| P2 | Aziz (nom à compléter) | amasmoudi-tech | Défauts rares (15 images) + protocole de test |
| P3 | Jawad (nom à compléter) | À COMPLÉTER | Pompes (SKAB) + pipeline et reproductibilité |

## Installation

1. Cloner le dépôt du groupe, puis `uv sync`.
2. Télécharger NEU-DET depuis Kaggle et le placer dans `donnees/NEU/` (README du dépôt du cours, section Données).
3. SKAB se télécharge automatiquement avec `tp.charger_skab()`.

## Lancer le pipeline

```bash
uv run python projet/run.py --etape tout
```

- Durée mesurée sur une machine de l'école : **À COMPLÉTER** (objectif < 15 min à partir des sauvegardes).
- `--reentrainer` refait les entraînements (plusieurs heures sur CPU).
- Les sauvegardes (`projet/modeles/`, `projet/cache/`) ne sont pas versionnées : **À COMPLÉTER** (où les récupérer).

## Où sont les résultats

`projet/sorties/` (un fichier CSV par étape) et `projet/rapport.pdf`.

## Architecture du dépôt

```
README.md
projet/
  run.py            point d'entrée unique                      (P3)
  config.py         chemins, graines, hypothèses de coût       (cadrage commun, P3)
  couts.py          seuil minimisant le coût attendu           (P2)
  test_final.py     seul code qui lit le test, lancé une fois  (P2)
  journal.md        trace des expériences de validation
  toles/            NEU-DET : référence SVM, YOLO, classifieur (P1)
  rares/            réduction à 15 images, solutions           (P2)
  pompes/           SKAB : référence, autoencodeur             (P3)
  modeles/ cache/ sorties/   non versionnés
  rapport.pdf
prenom_nom/         TD de chaque membre (.py + __marimo__/*.html)
outils/, pyproject.toml, uv.lock   viennent du dépôt du cours : ne pas modifier
```

## Règles de travail

- **Le test n'est lu qu'une fois**, par `projet/test_final.py`, à la date prévue. Tous les choix se font sur la validation.
- Un seul découpage NEU : `tp.decoupage_neu()`. SKAB : découpage par expérience, statistiques sur l'entraînement seul.
- Une branche par tâche (`p1-svm`, `p2-reduction`, ...), une PR par issue (`Closes #n`), relue par un autre membre.
- Chaque expérience de validation est notée dans le Google Sheet (onglet « Journal validation »).
- Petits commits réguliers avec son propre compte : l'historique est noté.

## Usage des outils d'IA

**À COMPLÉTER** (une ligne : outils utilisés et pour quoi faire).
