"""Pompes : choix du seuil avec les coûts, et résultats expérience par expérience.

On compte des événements et pas des secondes : anomalie vue ou pas, et nombre de fausses alertes.
On alerte si k fenêtres de suite dépassent le seuil. Deux alertes à moins de FUSION s comptent pour une,
et une alerte jusqu'à ANTICIPATION s avant l'anomalie compte comme détection.

uv run python -m projet.pompes.evaluation   (--graines pour réentraîner l'autoencodeur sur 3 graines)
"""
import json
import statistics
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from projet import config
from projet.pompes import autoencodeur, donnees, reference
import tp_utils as tp  # après projet : config ajoute outils/ au chemin

K_GRILLE = (1, 3, 5, 10, 20)   # fenêtres de suite au-dessus du seuil
FUSION = 60                    # 2 alertes à moins de 60 s = 1 intervention
ANTICIPATION = 10              # alerte jusqu'à 10 s en avance = détection
N_SEUILS = 1000                # seuils essayés (quantiles des scores)
GRAINES = (0, 1, 2)            # pour la dispersion de l'autoencodeur
RAPPORTS = (10, 50, 200)       # panne = 10, 50 ou 200 fausses alertes

FICHIER = config.CACHE / "pompes_evaluation.json"


# ==========================================================================
# 1. Des scores aux événements
# ==========================================================================
def scores_par_experience(segments, modele, stats, taille, fonction_scores):
    """{expérience : (t, score, y)} à partir de DEBUT_EVALUATION."""
    fen = donnees.fenetres(segments, taille, stats)
    s = fonction_scores(modele, fen["X"])
    garde = fen["t"] >= reference.DEBUT_EVALUATION
    return {nom: (fen["t"][garde & (fen["segment"] == nom)], s[garde & (fen["segment"] == nom)],
                  fen["y"][garde & (fen["segment"] == nom)])
            for nom in segments}


def suites(booleens):
    """[(debut, fin incluse)] de chaque suite de True."""
    b = np.r_[False, np.asarray(booleens, bool), False].astype(int)
    debuts, fins = np.flatnonzero(np.diff(b) == 1), np.flatnonzero(np.diff(b) == -1) - 1
    return list(zip(debuts.tolist(), fins.tolist()))


def alertes(score, seuil, k):
    """True à i si les k derniers scores sont >= seuil."""
    haut = (np.asarray(score) >= seuil).astype(int)
    return np.convolve(haut, np.ones(k, int))[:len(haut)] >= k


def analyser_experience(t, score, y, seuil, k):
    """Anomalies vues ou manquées, délais et fausses alertes d'une expérience."""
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
            apres += d > debut_anomalie  # après l'anomalie (retour au normal)
        fin_precedente = f
    return {"episodes": len(episodes), "manquees": delais.count(None), "delais": [x for x in delais if x is not None],
            "fausses_alertes": fausses, "fausses_apres": apres, "heures_normales": float((y == 0).sum() / 3600)}


def bilan(par_exp, seuil, k, cout_panne, cout_fa):
    """Totaux sur les expériences et coût."""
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
    """Essaie tous les k et seuils, garde le moins cher (puis le délai le plus court)."""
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
    """Charge un des deux modèles retenus (Référence ou Autoencodeur)."""
    if nom == "Référence":
        return (*reference.entrainer_retenue(parties), lambda m, X: m.scores(X))
    return (*autoencodeur.charger_retenu(parties, reentrainer), autoencodeur.scores)


def modeles_retenus(parties, reentrainer=False):
    """Les deux modèles retenus."""
    return {nom: charger_modele(nom, parties, reentrainer) for nom in ("Référence", "Autoencodeur")}


def graines_autoencodeur(parties):
    """Réentraîne l'autoencodeur avec chaque graine pour voir la dispersion."""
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
    """Applique le seuil et le k enregistrés (val pour vérifier, test dans test_final.py)."""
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
    """Refait la validation et vérifie qu'on retrouve le même coût."""
    parties = donnees.decouper()  # train et val seulement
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
    parties = donnees.decouper()  # train et val seulement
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

    # le moins cher, et la référence si égalité (plus simple)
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
