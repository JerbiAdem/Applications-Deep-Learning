# Projet Usine 4.0 — Applications du Deep Learning (ING3 IA, CY Tech)

Deux systèmes pour une usine : inspection des tôles d'acier (NEU-DET : type et position des défauts, y compris un
défaut rare appris sur 15 images) et surveillance des pompes (SKAB : détection d'anomalies sur les capteurs). Tous
les choix sont faits sur la validation et chiffrés en euros ; le test n'est lu qu'une fois, à la fin.

## Membres

| Rôle | Membre | GitHub | Partie |
|---|---|---|---|
| P1 | Adem JERBI | JerbiAdem | Inspection des tôles (NEU-DET) |
| P2 | Aziz MASMOUDI | amasmoudi-tech | Défauts rares (15 images), coûts et protocole de test |
| P3 | Jawad HARIZI | jawhrz | Pompes (SKAB), pipeline et reproductibilité |

## Installation

1. Installer uv (une fois par ordinateur, sans droits administrateur), puis fermer et rouvrir le terminal :

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Cloner le dépôt et créer l'environnement (uv installe aussi la bonne version de Python ; quelques minutes la
   première fois, le temps de télécharger PyTorch) :

   ```bash
   git clone https://github.com/JerbiAdem/Applications-Deep-Learning
   cd Applications-Deep-Learning
   uv sync
   ```

   Le dépôt est privé : accepter d'abord l'invitation de collaborateur reçue sur GitHub, puis cloner en étant
   connecté à ce compte.

3. NEU-DET (le seul jeu à télécharger à la main) : télécharger sur Kaggle (compte gratuit) l'archive
   que nous avons vérifiée, https://www.kaggle.com/datasets/zy12345/neudet (dossiers `NEU-DET/IMAGES` et
   `NEU-DET/ANNOTATIONS` : 1 800 images et leurs annotations `.xml`). Une autre version complète convient aussi. La
   décompresser dans `donnees/NEU/` à la racine du dépôt (le rangement en sous-dossiers n'a pas d'importance). Le
   découpage entraînement / validation / test est figé par nom d'image dans `projet/cache/decoupage_neu.json` : il ne dépend
   pas de l'archive. Pour vérifier l'archive (quelques secondes) :

   ```bash
   uv run python -m projet.toles.donnees
   ```

   La commande doit afficher « Boîtes de validation et de test conformes aux valeurs attendues : OK. »

4. SKAB se télécharge tout seul dans `donnees/skab/` au premier lancement.

## Lancer le pipeline

```bash
uv run python -m projet.run
```

- **Durée : environ 1 min** pour tout le pipeline (tôles, défauts rares, pompes, résultats du test) sur un
  portable récent, sans GPU nécessaire, à partir des sauvegardes du dépôt : 24 s mesurées le 20/12/2026 sur un
  Intel i5-1335U (25 s sur un Intel i7-14650HX et 63 s sur un Apple M5 le 19/12, avant l'ouverture du test).
- **Test de reclonage** (20/12/2026, i5-1335U) : clone dans un dossier vide, puis les étapes ci-dessus. `git clone` 14 s,
  `uv sync` 86 s, premier `projet.run` 115 s (téléchargement de SKAB compris), relance 50 s. Tout est « ok », avec les
  mêmes chiffres que sur nos machines.
- Le pipeline recharge les sauvegardes versionnées (`projet/modeles/` : poids retenus, `projet/cache/` : réglages
  et calculs longs) et vérifie qu'elles redonnent les chiffres de validation de `projet/journal.md`. Il ne refait
  aucun choix. Il se termine par les résultats sur le test : le test a été lu une seule fois par
  `projet/test_final.py`, et sa première lecture est enregistrée (date et commit) dans
  `projet/cache/test_final.json`. Par défaut, le pipeline affiche ces résultats sans relire le test.
- `--verifier-test` relit le test avec `projet/test_final.py` et vérifie que chaque partie est « identique à la
  première lecture ». C'est plus long, et la durée dépend beaucoup de la machine (pipeline complet, 20/12/2026) :

  | Machine | `uv run python -m projet.run --verifier-test` |
  |---|---|
  | Apple M5 | 215 s (3 min 35) |
  | Intel i7-14650HX, CPU | 823 s (13 min 43) |
  | Intel i5-1335U, CPU | 1 782 s (29 min 42) |

- `--etape toles`, `--etape rares` ou `--etape pompes` ne lance qu'une partie.
- `--reentrainer` refait les grilles de la référence des tôles, les seuils des tôles au coût minimal, les
  prédictions YOLO de la référence des défauts rares, l'entraînement de l'autoencodeur des pompes, puis le choix du seuil des pompes (quelques minutes sur CPU). Les
  entraînements YOLO (environ 25 min de GPU chacun) restent dans le code (`projet/toles/detecteur.py`,
  `projet/rares/`) mais ne sont pas relancés par le pipeline.
- Une étape qui échoue (par exemple NEU-DET absent) n'arrête pas les suivantes ; le bilan final indique l'étape
  en échec et la durée de chacune.

Chaque partie se relance aussi seule, avec ses réglages sur la validation :

| Commande | Ce qu'elle refait |
|---|---|
| `uv run python -m projet.toles.reference_svm --reregler` | grilles du SVM et de la localisation classique, comparaison avec YOLO |
| `uv run python -m projet.toles.evaluation` | seuils de YOLO et de l'hybride au coût minimal, coûts et sensibilité (tôles) |
| `uv run python -m projet.rares.reference_svm` | SVM des défauts rares en mode réduit (`--recalculer` : prédictions YOLO aussi) |
| `uv run python -m projet.pompes.reference` | grille de la référence des pompes (ACP, Isolation Forest) |
| `uv run python -m projet.pompes.autoencodeur` | grille des autoencodeurs (Conv1D, LSTM) |
| `uv run python -m projet.pompes.evaluation` | seuil et k des pompes au coût minimal (`--graines` : 3 graines de l'autoencodeur) |

## Où sont les résultats

- `projet/sorties/` (régénéré à chaque lancement, non versionné) : un CSV par étape et `run.log`, copie de tout ce
  que le pipeline affiche.

  | Fichier | Contenu |
  |---|---|
  | `toles_yolo_graines.csv` | mAP@0.5 de YOLO, global et par classe, moyenne ± écart-type sur 3 graines (validation) |
  | `toles_couts.csv` | coût par tôle de YOLO, de l'hybride et de la référence, au seuil du coût minimal (validation) |
  | `rares_<solution>.csv` | défaut rare : AP complet, réduit à 15 images, et perte, par classe (validation) |
  | `rares_svm.csv` | défaut rare : SVM sans deep learning (complet, réduit, solutions) contre YOLO, rappel scratches et accuracy par tôle (validation) |
  | `pompes_validation.csv` | pompes, expérience par expérience : anomalie vue, délai, fausses alertes (validation) |
  | `test_*.csv` | résultats sur le test (première lecture) : tôles, défauts rares, bilan des pompes ; `test_pompes.csv` (expérience par expérience) avec `--verifier-test` |
  | `run.log` | toute la sortie, dont les résultats sur le test |

- `projet/journal.md` : toutes les expériences de validation, avec les règles de décision fixées avant les résultats.
- `projet/rapport.pdf` : le rapport pour la direction de l'usine.

## Architecture du dépôt

```
README.md
projet/
  run.py            point d'entrée unique                      (P3)
  config.py         chemins, graines, hypothèses de coût       (cadrage commun, P3)
  couts.py          seuil minimisant le coût attendu           (P2)
  test_final.py     seul code qui lit le test, lancé une fois  (P2)
  journal.md        trace des expériences de validation
  toles/            NEU-DET : référence SVM, YOLO, évaluation par les coûts (P1)
  rares/            réduction à 15 images, solutions, référence SVM   (P2)
  pompes/           SKAB : référence, autoencodeur, seuil      (P3)
  modeles/ cache/   sauvegardes versionnées (poids, calculs longs) ; sorties/ non versionné
  rapport.pdf
prenom_nom/         TD de chaque membre (.py + __marimo__/*.html) : adem_jerbi/, aziz_masmoudi/, jawad_harizi/
outils/, pyproject.toml, uv.lock   viennent du dépôt du cours : ne pas modifier
```

## Règles de travail

- **Le test n'est lu qu'une fois**, par `projet/test_final.py`, à la date prévue. Tous les choix se font sur la validation.
- Un seul découpage NEU, figé dans `projet/cache/decoupage_neu.json` et lu par `projet/toles/donnees.py`. SKAB : découpage par expérience, statistiques sur l'entraînement seul.
- Une branche par tâche (`p1-svm`, `p2-reduction`, ...), une PR par issue (`Closes #n`), relue par un autre membre.
- Chaque expérience de validation est notée dans `projet/journal.md` (preuve qu'aucun réglage n'est fait sur le test).
- Petits commits réguliers.

## Usage des outils d'IA

Nous avons utilisé Claude pour obtenir plus vite des relectures du code de nos pull requests et nous assurer de sa qualité.
