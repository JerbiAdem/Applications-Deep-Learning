# Organisation du projet Usine 4.0 — à lire par Adem et Jawad

Ce document explique ce qui a déjà été mis en place, l'architecture du projet et la façon de travailler à trois.
Le sujet complet est dans [`SUJET.md`](SUJET.md).

---

## 1. Ce qui a été fait jusqu'ici

| Quoi | Où |
|---|---|
| Dépôt du groupe relié au dépôt du cours (étape 3 du README du cours) | `origin` = notre dépôt, `prof` = dépôt du cours |
| Squelette du projet : dossiers et fichiers **vides**, chacun avec son rôle et son propriétaire | `projet/` (PR #22) |
| README du groupe (sections « À COMPLÉTER » à réécrire avec nos mots) | `README.md` (PR #22) |
| 21 issues = 21 tâches, chacune fermée par une PR | Onglet *Issues* du dépôt, étiquettes `P1` `P2` `P3` `Commun` |
| 4 jalons : J2 Cadrage, J7 Mi-parcours, J11 Test final, J14 Rendu | Onglet *Milestones* |
| Google Sheet de suivi (tâches, journal de validation, coûts, résultats) | « Suivi Projet Usine 4.0 » (lien envoyé à part) |

**Comment on l'a fait :** Aziz a préparé l'architecture, le découpage en tâches, le squelette et le Sheet avec l'aide
d'un assistant IA (Claude). **Aucun code du pipeline ni texte du rapport n'a été généré** : les modules sont vides,
chacun écrit son code et sa section. On le mentionnera dans la ligne « usage des outils d'IA » du rapport et du
README, comme le sujet le demande.

---

## 2. Répartition

| Rôle | Qui | Partie | Issues |
|---|---|---|---|
| **P1** | Adem | Inspection des tôles (NEU-DET) | #4, #19, #5, #6, #7, #8 |
| **P2** | Aziz | Défauts rares (15 images) + protocole de test + `couts.py` | #9, #10, #11, #12, #13, #20 |
| **P3** | Jawad | Pompes (SKAB) + `run.py`, README, reproductibilité | #3, #21, #14, #15, #16, #17 |
| Tous | | Cadrage, TD dans `prenom_nom/`, rapport | #1, #2, #18 |

Pourquoi ce découpage : tôles + défauts rares valent 11 points sur 20, on y met deux personnes. P3 prend les pompes
(3 points) **et** la reproductibilité (2 points), qui demande qu'une personne garde une vue sur tout le pipeline.

**Dépendance à surveiller :** P2 réutilise le YOLO de P1. Adem livre tôt (vers J4) une fonction
`entrainer_yolo(liste_images_train, ...)` dans `toles/detecteur.py`. En attendant, Aziz avance sur ce qui n'en dépend pas.

---

## 3. Architecture du projet

```
projet/
  run.py            point d'entrée unique, relance tout en < 15 min        (Jawad)
  config.py         chemins, graines, HYPOTHÈSES DE COÛT                   (figé ensemble, Jawad)
  couts.py          seuil qui minimise le coût attendu, pour les 3 parties (Aziz)
  test_final.py     SEUL code qui lit le test, lancé une fois à J11        (Aziz)
  journal.md        trace des expériences de validation
  toles/            donnees, reference_svm, detecteur, classifieur,
                    evaluation, robustesse                                 (Adem)
  rares/            reduction, solutions, experiences                      (Aziz)
  pompes/           donnees, reference, autoencodeur, evaluation           (Jawad)
  modeles/ cache/   sauvegardes versionnées (poids, calculs longs) ; sorties/ non versionné
```

Les choix principaux (détaillés dans les issues) :

- **Tôles :** référence sans deep learning = descripteurs LBP/GLCM/HOG + SVM réglé sur la validation. Deep learning =
  YOLO (type + boîte). Variante à tester sur la validation : un classifieur CNN qui corrige la classe des boîtes
  (possible car chaque image NEU n'a qu'un seul type de défaut). Résultats **par classe**, seuil issu des coûts.
- **Défauts rares :** une classe intermédiaire choisie sur la validation à J7. On réduit **l'entraînement seulement** à
  15 images, sur 3 à 5 tirages (graines). On compare complet / réduit naïf / réduit + solutions (augmentation,
  suréchantillonnage, copy-paste, prototypes). Poids de départ ImageNet/COCO, jamais le modèle NEU complet.
- **Pompes :** découpage **par expérience** (jamais aléatoire). Normalisation et seuils calculés sur l'entraînement
  seul. Référence PCA ou Isolation Forest, puis autoencodeur LSTM/Conv1D. Analyse expérience par expérience :
  anomalies manquées, fausses alertes, délai avant la première alerte.
- **`run.py`** recharge les poids et le cache s'ils existent, sinon réentraîne (`--reentrainer`).

---

## 4. Façon de travailler

### Règles non négociables (sinon on perd des points)
1. **Le test n'est lu qu'une fois**, par `test_final.py`, à J11, tous ensemble. Tous les choix se font sur la validation.
2. **Un seul découpage NEU** : `tp.decoupage_neu()`, pour tous les modèles.
3. **Les hypothèses de coût** sont fixées ensemble à la réunion de cadrage (#1). Personne ne les change seul.
4. Chaque expérience de validation est notée dans **`projet/journal.md`** (le prof ne voit pas le Sheet). C'est notre preuve
   qu'aucun réglage n'a été fait sur le test.
5. Code **commenté**, écrit par nous. Le sujet demande de limiter l'IA.

### Cycle d'une tâche
```bash
git switch main && git pull                 # partir de la dernière version
git switch -c p1-svm                        # une branche par issue : p<rôle>-<sujet>
# ... coder, commiter souvent avec son propre compte ...
git push -u origin p1-svm
gh pr create --fill                         # ou depuis GitHub ; écrire "Closes #19" dans la description
```
- Un **autre membre relit** la PR avant de la fusionner. L'historique et les relectures sont notés.
- On met la ligne de la tâche à jour dans le Sheet (statut, branche, PR).
- Petits commits fréquents. Pas de commit géant la veille du rendu.

### Récupérer les nouveaux TD du cours
Quand on clone notre dépôt, on n'a que `origin`. Pour recevoir les nouveaux TD, chacun ajoute une fois le dépôt du prof :
```bash
git remote add prof https://github.com/FranklinB13/applications-modeles-ia-td
git remote -v          # doit afficher origin (notre dépôt) et prof (le cours)
```
Puis, quand le prof publie quelque chose (une seule personne le fait pour le groupe, et prévient les autres) :
```bash
git switch main && git pull origin main
git pull prof main     # fusionne les nouveautés du cours
git push origin main
```

### Rituels
- **Réunion de cadrage (1 h, J1–J2)** : coûts, graines, découpage SKAB, dates des jalons.
- **Point de 15 min tous les 2 jours** : ce que j'ai fini, ce qui me bloque, ce dont j'ai besoin.
- **J7** : tous les résultats de validation, choix de la classe rare.
- **J11** : test final ensemble. **J14** : reclonage dans un dossier vide et chronométrage, push la veille.

### Les TD (bonus individuel, 2 points)
Chacun copie **ses** TD dans `prenom_nom/` (minuscules, sans accent) : le `.py` **et** le `.html` de `__marimo__/`.
Dans la cellule d'import, remplacer `Path(mo.notebook_dir()) / "outils"` par `Path(mo.notebook_dir()).parent / "outils"`.

---

## 5. À faire maintenant

**Adem**
- [ ] Passer le dépôt en **privé** (Settings → Danger Zone)
- [ ] Ajouter en collaborateurs `FranklinB13` et Jawad
- [ ] Relire et fusionner la PR #22
- [ ] Commencer #4 (chargement NEU) puis #5 (YOLO + `entrainer_yolo`)

**Jawad**
- [ ] Accepter l'invitation, cloner, `uv sync`
- [ ] Donner son compte GitHub pour qu'on lui assigne les issues P3
- [ ] Commencer #3 (`run.py`) puis #21 (SKAB)

**Tous**
- [ ] Caler la réunion de cadrage (#1)
- [ ] Copier ses TD dans `prenom_nom/` (#2)
