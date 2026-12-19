"""Partie 3, pompes : seuil par les coûts, analyse expérience par expérience.

Ce que l'usine veut savoir n'est pas une AP, mais, pour chaque essai de la pompe : l'anomalie a-t-elle été vue ?
combien de temps après son début ? combien de fois a-t-on dérangé un technicien pour rien ? On transforme donc
les scores (une valeur par seconde, celle de la fenêtre qui se termine à cet instant) en alertes, puis on compte
des ÉVÉNEMENTS :
- règle d'alerte : on alerte à l'instant t si les k dernières fenêtres ont toutes un score >= seuil. k > 1 filtre
  les pics isolés, au prix de k - 1 secondes de retard ;
- une alerte est une suite de secondes en alerte ; elle se juge au moment où elle SE DÉCLENCHE, seul moment où
  l'on appelle un technicien ;
- une anomalie est vue si une alerte se déclenche pendant l'épisode, ou au plus ANTICIPATION secondes avant son
  début étiqueté (l'étiquette est imprécise de quelques secondes) ; son délai est le temps entre le début de
  l'épisode et ce déclenchement (négatif si l'alerte est en avance). Pas plus de 10 s : dans SKAB, l'anomalie est
  provoquée à un instant donné, rien ne peut l'annoncer une minute avant ; avec 60 s, la grille choisit un seuil
  plus bas dont les alertes aléatoires tombent dans la fenêtre (voir journal.md, notes du 19/12). Une alerte
  déclenchée plus tôt ne compte pas comme détection : sinon, alerter en permanence « verrait » toutes les
  anomalies sans aucun déclenchement en fonctionnement normal ;
- une fausse alerte est une alerte qui se déclenche en fonctionnement normal, sauf si elle suit de moins de FUSION
  secondes la fin de l'alerte précédente (le technicien est encore sur place : pas de nouveau déplacement) ou si
  elle compte comme détection en avance.
Coût = POMPES_COUT_PANNE × anomalies manquées + POMPES_COUT_FAUSSE_ALERTE × fausses alertes (config.py). On ne
peut pas passer par couts.seuil_cout_minimal, qui compte des exemples (ici des secondes) : une anomalie de 400 s
y vaudrait 400 pannes. On en garde la convention (score élevé = anomalie, alerte si score >= seuil) et la règle
d'égalité (à coût égal, le seuil le plus haut, qui alerte le moins).

Seuil et k sont choisis sur la VALIDATION, pour chacun des deux modèles retenus (référence et autoencodeur), sur
les instants communs à toutes les tailles de fenêtre (reference.DEBUT_EVALUATION). Le test n'est jamais lu ici :
test_final.py appliquera tel quel le choix écrit dans projet/cache/pompes_evaluation.json.

Lancer `uv run python -m projet.pompes.evaluation` refait le choix (quelques minutes). `--graines` réentraîne en
plus l'autoencodeur retenu sur 3 graines (quelques minutes de plus sur CPU) pour mesurer sa dispersion. run.py,
lui, ne refait pas le choix : il l'applique tel quel à la validation (verifier_cache), sauf avec --reentrainer.
"""
import json
import statistics
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from projet import config
from projet.pompes import autoencodeur, donnees, reference
import tp_utils as tp  # importé après projet, dont config.py rend outils/ accessible

K_GRILLE = (1, 3, 5, 10, 20)   # nombre de fenêtres consécutives au-dessus du seuil avant d'alerter
FUSION = 60                    # deux alertes à moins de 60 s d'écart = une seule intervention
ANTICIPATION = 10              # une alerte au plus 10 s avant le début étiqueté d'une anomalie la détecte
N_SEUILS = 1000                # seuils essayés : quantiles des scores de validation
GRAINES = (0, 1, 2)            # dispersion de l'autoencodeur retenu (la graine 0 est celle du modèle versionné)
RAPPORTS = (10, 50, 200)       # sensibilité : panne non vue = 10, 50 ou 200 interventions inutiles

FICHIER = config.CACHE / "pompes_evaluation.json"


# ==========================================================================
# 1. Des scores aux événements
# ==========================================================================
def scores_par_experience(segments, modele, stats, taille, fonction_scores):
    """{expérience : (t, score, y)}, sur les instants évalués (t >= DEBUT_EVALUATION) de chaque expérience."""
    fen = donnees.fenetres(segments, taille, stats)
    s = fonction_scores(modele, fen["X"])
    garde = fen["t"] >= reference.DEBUT_EVALUATION
    return {nom: (fen["t"][garde & (fen["segment"] == nom)], s[garde & (fen["segment"] == nom)],
                  fen["y"][garde & (fen["segment"] == nom)])
            for nom in segments}


def suites(booleens):
    """Début et fin (incluse) de chaque suite de True : [(debut, fin), ...]."""
    b = np.r_[False, np.asarray(booleens, bool), False].astype(int)
    debuts, fins = np.flatnonzero(np.diff(b) == 1), np.flatnonzero(np.diff(b) == -1) - 1
    return list(zip(debuts.tolist(), fins.tolist()))


def alertes(score, seuil, k):
    """True à l'instant i si les k derniers scores (i - k + 1 à i) sont tous >= seuil."""
    haut = (np.asarray(score) >= seuil).astype(int)
    return np.convolve(haut, np.ones(k, int))[:len(haut)] >= k


def analyser_experience(t, score, y, seuil, k):
    """Épisodes vus ou manqués, délais, fausses alertes d'une expérience."""
    episodes = suites(y == 1)
    declenchements = suites(alertes(score, seuil, k))
    delais, detections = [], set()
    for a, b in episodes:
        dans = [d for d, _ in declenchements if a <= d <= b or (d < a and t[a] - t[d] <= ANTICIPATION)]
        delais.append(int(t[dans[0]] - t[a]) if dans else None)
        detections.update(dans[:1])
    fausses, apres, fin_precedente = 0, 0, None
    debut_anomalie = episodes[0][0] if episodes else len(y)
    for d, f in declenchements:
        if (y[d] == 0 and d not in detections
                and (fin_precedente is None or t[d] - t[fin_precedente] > FUSION)):
            fausses += 1
            apres += d > debut_anomalie  # après l'anomalie : retour au régime normal, plus difficile à juger
        fin_precedente = f
    return {"episodes": len(episodes), "manquees": delais.count(None), "delais": [x for x in delais if x is not None],
            "fausses_alertes": fausses, "fausses_apres": apres, "heures_normales": float((y == 0).sum() / 3600)}


def bilan(par_exp, seuil, k, cout_panne, cout_fa):
    """Somme sur les expériences, et coût."""
    r = [analyser_experience(*v, seuil, k) for v in par_exp.values()]
    manquees, fausses = sum(x["manquees"] for x in r), sum(x["fausses_alertes"] for x in r)
    delais = [d for x in r for d in x["delais"]]
    heures = sum(x["heures_normales"] for x in r)
    return {"seuil": float(seuil), "k": k, "cout": cout_panne * manquees + cout_fa * fausses,
            "manquees": manquees, "episodes": sum(x["episodes"] for x in r), "fausses_alertes": fausses,
            "fausses_par_heure": fausses / heures, "delai_median": statistics.median(delais) if delais else None,
            "delai_max": max(delais) if delais else None}


# ==========================================================================
# 2. Choix du seuil et de k sur la validation
# ==========================================================================
def regler(par_exp, cout_panne=config.POMPES_COUT_PANNE, cout_fa=config.POMPES_COUT_FAUSSE_ALERTE):
    """Grille k × seuil. Coût minimal ; à égalité, délai médian le plus court, puis seuil le plus haut."""
    tous = np.concatenate([s for _, s, _ in par_exp.values()])
    seuils = np.unique(np.quantile(tous, np.linspace(0, 1, N_SEUILS)))
    essais = [bilan(par_exp, s, k, cout_panne, cout_fa) for k in K_GRILLE for s in seuils]
    return min(essais, key=lambda e: (e["cout"], e["delai_median"] if e["delai_median"] is not None
                                      else float("inf"), -e["seuil"]))


def tableau_experiences(par_exp, seuil, k):
    lignes = []
    for nom, v in par_exp.items():
        r = analyser_experience(*v, seuil, k)
        lignes.append({"expérience": nom, "anomalie vue": "non" if r["manquees"] else "oui",
                       "délai (s)": r["delais"][0] if r["delais"] else "—",
                       "fausses alertes avant l'anomalie": r["fausses_alertes"] - r["fausses_apres"],
                       "fausses alertes après": r["fausses_apres"],
                       "heures normales": round(r["heures_normales"], 2)})
    return pd.DataFrame(lignes)


# ==========================================================================
# 3. Les deux modèles retenus, et la dispersion de l'autoencodeur
# ==========================================================================
def charger_modele(nom, parties, reentrainer=False):
    """(modele, stats, taille, fonction de score) du modèle retenu « Référence » ou « Autoencodeur ».

    La référence (Isolation Forest, graine fixée) se réentraîne en quelques secondes : elle l'est à chaque fois.
    L'autoencodeur est rechargé depuis ses poids versionnés, sauf avec reentrainer=True.
    """
    if nom == "Référence":
        return (*reference.entrainer_retenue(parties), lambda m, X: m.scores(X))
    return (*autoencodeur.charger_retenu(parties, reentrainer), autoencodeur.scores)


def modeles_retenus(parties, reentrainer=False):
    """{nom : (modele, stats, taille, fonction de score)} pour la référence et l'autoencodeur retenus."""
    return {nom: charger_modele(nom, parties, reentrainer) for nom in ("Référence", "Autoencodeur")}


def graines_autoencodeur(parties):
    """Réentraîne l'autoencodeur retenu avec chaque graine : AP de validation et coût minimal."""
    retenue = json.loads(autoencodeur.FICHIER_RETENU.read_text(encoding="utf-8"))
    stats = donnees.statistiques(parties["train"], retenue["recalage"])
    train = donnees.fenetres(parties["train"], retenue["taille"], stats)["X"]
    resultats = []
    for g in GRAINES:
        modele, _ = tp.entrainer_autoencodeur(autoencodeur.construire(retenue["architecture"], g), train,
                                              epoques=retenue["epoques"])
        par_exp = scores_par_experience(parties["val"], modele, stats, retenue["taille"], autoencodeur.scores)
        y = np.concatenate([v[2] for v in par_exp.values()])
        s = np.concatenate([v[1] for v in par_exp.values()])
        choix = regler(par_exp)
        resultats.append({"graine": g, "ap_val": round(float(average_precision_score(y, s)), 3),
                          "cout_val": choix["cout"], "manquees": choix["manquees"],
                          "fausses_alertes": choix["fausses_alertes"]})
        print(f"  graine {g} : AP val {resultats[-1]['ap_val']:.3f}, coût minimal {choix['cout']} € "
              f"({choix['manquees']} manquée(s), {choix['fausses_alertes']} fausse(s) alerte(s))")
    return resultats


def appliquer(parties, partie, reentrainer=False):
    """Applique TEL QUEL le choix écrit dans FICHIER (modèle, seuil, k) à une partie, sans rien re-régler.

    partie = "val" pour vérifier que le cache redonne les chiffres du réglage (run.py), "test" pour test_final.py,
    seul à lire le test (parties = donnees.decouper(avec_test=True)). Renvoie (nom du modèle, bilan, tableau
    expérience par expérience).
    """
    sauve = json.loads(FICHIER.read_text(encoding="utf-8"))
    cp, cf = config.POMPES_COUT_PANNE, config.POMPES_COUT_FAUSSE_ALERTE
    if sauve["couts"] != {"panne": cp, "fausse_alerte": cf}:
        raise ValueError(f"Les coûts de config.py ({cp} €, {cf} €) ne sont plus ceux du choix enregistré "
                         f"{sauve['couts']} : relancer `uv run python -m projet.pompes.evaluation` sur la validation.")
    nom = sauve["retenu"]
    seuil, k = sauve["choix"][nom]["seuil"], sauve["choix"][nom]["k"]
    par_exp = scores_par_experience(parties[partie], *charger_modele(nom, parties, reentrainer))
    return nom, bilan(par_exp, seuil, k, cp, cf), tableau_experiences(par_exp, seuil, k)


def verifier_cache(reentrainer=False):
    """Validation avec le choix enregistré : doit redonner exactement le coût du réglage. Écrit le tableau CSV."""
    parties = donnees.decouper()  # entraînement et validation seulement
    sauve = json.loads(FICHIER.read_text(encoding="utf-8"))
    nom, resultat, tableau = appliquer(parties, "val", reentrainer)
    afficher_choix(nom, resultat)
    print(tableau.to_string(index=False))
    tableau.to_csv(config.SORTIES / "pompes_validation.csv", index=False)
    if resultat["cout"] != sauve["choix"][nom]["cout"]:
        raise ValueError(f"Le choix enregistré donne {resultat['cout']} € sur la validation au lieu de "
                         f"{sauve['choix'][nom]['cout']} € : modèle ou cache incohérent.")
    return resultat


def afficher_choix(nom, c):
    print(f"  {nom:<13} seuil {c['seuil']:.4g}, k = {c['k']:>2} : coût {c['cout']:>6} €  |  "
          f"{c['manquees']} / {c['episodes']} anomalies manquées, {c['fausses_alertes']} fausses alertes "
          f"({c['fausses_par_heure']:.2f} / h), délai médian {c['delai_median']} s (max {c['delai_max']} s)")


def main(refaire_graines=False, reentrainer=False):
    parties = donnees.decouper()  # entraînement et validation seulement
    ancien = json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}
    cp, cf = config.POMPES_COUT_PANNE, config.POMPES_COUT_FAUSSE_ALERTE
    print(f"Coûts (config.py) : panne non vue {cp} €, intervention inutile {cf} € (rapport {cp / cf:.0f}).")
    print(f"Validation : {len(parties['val'])} expériences, instants à partir de "
          f"{reference.DEBUT_EVALUATION} s.\n")

    print("1. Seuil et k au coût minimal sur la validation :")
    scores, choix = {}, {}
    for nom, (modele, stats, taille, f) in modeles_retenus(parties, reentrainer).items():
        scores[nom] = scores_par_experience(parties["val"], modele, stats, taille, f)
        choix[nom] = regler(scores[nom])
        afficher_choix(nom, choix[nom])
    print(f"  Pour comparaison, n'alerter jamais coûte {len(parties['val']) * cp} €.")

    print("\n2. Sensibilité au rapport des coûts (seuil et k re-choisis pour chaque rapport) :")
    sensibilite = {}
    for rapport in RAPPORTS:
        for nom in scores:
            c = regler(scores[nom], rapport * cf, cf)
            sensibilite[f"{nom}, rapport {rapport}"] = c
            afficher_choix(f"{nom[:5]} ×{rapport}", c)

    # Le modèle du pipeline : coût minimal ; à égalité, la référence, plus simple et plus rapide.
    retenu = min(choix, key=lambda n: (choix[n]["cout"], n != "Référence"))
    print(f"\n3. Expérience par expérience, modèle retenu pour le pipeline : {retenu}")
    print(tableau_experiences(scores[retenu], choix[retenu]["seuil"], choix[retenu]["k"]).to_string(index=False))

    graines = ancien.get("graines_autoencodeur")
    print("\n4. Autoencodeur retenu, 3 graines :")
    if refaire_graines or not graines:
        graines = graines_autoencodeur(parties)
    else:
        for g in graines:
            print(f"  graine {g['graine']} : AP val {g['ap_val']:.3f}, coût minimal {g['cout_val']} €  (cache)")
    aps = [g["ap_val"] for g in graines]
    print(f"  AP val {statistics.mean(aps):.3f} ± {statistics.stdev(aps):.3f} (moyenne ± écart-type) ; "
          f"référence {reference.charger_retenue()['ap_val']:.3f}")

    FICHIER.write_text(json.dumps({
        "couts": {"panne": cp, "fausse_alerte": cf}, "k_grille": K_GRILLE, "fusion_s": FUSION,
        "anticipation_s": ANTICIPATION, "cout_sans_alerte": len(parties["val"]) * cp,
        "choix": choix, "retenu": retenu, "sensibilite": sensibilite, "graines_autoencodeur": graines},
        indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(refaire_graines="--graines" in sys.argv)
