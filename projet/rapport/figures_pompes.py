"""Figures de la section « pompes » du rapport, depuis les sauvegardes versionnées (VALIDATION seulement).

Lancer `uv run python -m projet.rapport.figures_pompes` : écrit projet/rapport/figures/fig_pompes_*.png, insérées
dans projet/rapport/rapport.docx. Rien n'est re-réglé : le modèle, le seuil et k sont ceux de
projet/cache/pompes_evaluation.json. Le test n'est pas lu ici (seul test_final.py le lit).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from projet import config
from projet.pompes import donnees, evaluation

SORTIE = config.RACINE / "projet" / "rapport" / "figures"
SORTIE.mkdir(parents=True, exist_ok=True)
# Mêmes couleurs et même style que figures_rares.py, pour que les figures du rapport aillent ensemble.
BLEU, ORANGE = "#257de0", "#f47230"
TXT, TXT2, GRILLE = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False})
EXPERIENCE = "valve1_02"  # exemple : anomalie vue en 6 s, et une fausse alerte avant (journal, 19/12)


def enregistrer(fig, nom):
    fig.savefig(SORTIE / f"{nom}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


sauve = json.loads(evaluation.FICHIER.read_text(encoding="utf-8"))
cp, cf = sauve["couts"]["panne"], sauve["couts"]["fausse_alerte"]
parties = donnees.decouper()  # entraînement et validation seulement
par_modele = {nom: evaluation.scores_par_experience(parties["val"], *evaluation.charger_modele(nom, parties))
              for nom in sauve["choix"]}

# ---- Figure 1 : coût sur la validation selon le seuil, pour chaque modèle à son k retenu ----
# Abscisse commune aux deux modèles : la part des secondes de validation au-dessus du seuil (leurs scores n'ont
# pas la même échelle). Plus on alerte, moins on manque de pannes, mais plus on dérange le technicien.
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for (nom, par_exp), couleur, decalage in zip(par_modele.items(), (BLEU, ORANGE), ((8, -18), (8, 10))):
    choix = sauve["choix"][nom]
    tous = np.concatenate([s for _, s, _ in par_exp.values()])
    parts = np.linspace(0.002, 0.55, 400)
    seuils = np.quantile(tous, 1 - parts)
    couts = [evaluation.bilan(par_exp, s, choix["k"], cp, cf)["cout"] for s in seuils]
    ax.plot(100 * parts, np.array(couts) / 1000, color=couleur, lw=2, label=f"{nom} (k = {choix['k']})")
    part_choix = float((tous >= choix["seuil"]).mean())
    ax.plot(100 * part_choix, choix["cout"] / 1000, "o", ms=8, color=couleur, mec="white", mew=2, zorder=3)
    ax.annotate(f"seuil retenu : {choix['cout']:,} €".replace(",", " "), (100 * part_choix, choix["cout"] / 1000),
                xytext=decalage, textcoords="offset points", color=TXT, fontsize=9)
ax.axhline(sauve["cout_sans_alerte"] / 1000, color=TXT2, lw=1, ls="--")
ax.text(55, sauve["cout_sans_alerte"] / 1000, "sans aucune alerte : 160 000 €", ha="right", va="bottom",
        color=TXT2, fontsize=9)
ax.set_xlabel("Part des secondes de validation au-dessus du seuil (%)")
ax.set_ylabel("Coût sur la validation (milliers d'€)")
ax.set_ylim(0, 175)
ax.grid(axis="y", color=GRILLE)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.9))
enregistrer(fig, "fig_pompes_cout_seuil")

# ---- Figure 2 : une expérience de validation, score de la référence dans le temps ----
nom = sauve["retenu"]
choix = sauve["choix"][nom]
t, s, y = par_modele[nom][EXPERIENCE]
r = evaluation.analyser_experience(t, s, y, choix["seuil"], choix["k"])
declenchements = evaluation.suites(evaluation.alertes(s, choix["seuil"], choix["k"]))
episodes = evaluation.suites(y == 1)
debut = t[episodes[0][0]]
detection = debut + r["delais"][0] if r["delais"] else None

fig, ax = plt.subplots(figsize=(7.2, 3.2))
for a, b in episodes:
    ax.axvspan((t[a] - t[0]) / 60, (t[b] - t[0]) / 60, color=ORANGE, alpha=0.15, lw=0)
ax.plot((t - t[0]) / 60, s, color=BLEU, lw=1)
ax.axhline(choix["seuil"], color=TXT, lw=1, ls="--")
ax.text(0, choix["seuil"] + 0.002, f"seuil ({choix['seuil']:.3f})", va="bottom", ha="left", color=TXT, fontsize=9)
# Comme dans evaluation.analyser_experience : un déclenchement à moins de FUSION s de la fin du précédent ne
# rappelle pas le technicien. On n'annote que les déclenchements qui comptent (une intervention chacun).
fin_precedente = None
for d, f in declenchements:
    ax.plot((t[d] - t[0]) / 60, s[d], "o", ms=4, color=TXT2, zorder=3)
    nouvelle = fin_precedente is None or t[d] - t[fin_precedente] > evaluation.FUSION
    vue = detection is not None and t[d] == detection
    if vue or nouvelle:
        texte = f"alerte : anomalie vue ({r['delais'][0]} s)" if vue else "fausse alerte (1 intervention)"
        ax.annotate(texte, ((t[d] - t[0]) / 60, s[d]), xytext=(0, 22), textcoords="offset points",
                    ha="center", fontsize=9, color=TXT, arrowprops={"arrowstyle": "->", "color": TXT2})
    fin_precedente = f
ax.set_ylim(top=ax.get_ylim()[1] + 0.012)
ax.text((debut - t[0]) / 60 + 0.15, ax.get_ylim()[0] + 0.003, "anomalie (étiquette)", va="bottom", color=TXT2,
        fontsize=9)
ax.set_xlabel(f"Temps depuis le début de l'expérience {EXPERIENCE} (minutes)")
ax.set_ylabel(f"Score d'anomalie ({nom})")
ax.grid(axis="y", color=GRILLE)
enregistrer(fig, "fig_pompes_experience")

print("figures :", sorted(p.name for p in SORTIE.glob("fig_pompes_*.png")))
print(f"{EXPERIENCE} : délai {r['delais']}, fausses alertes {r['fausses_alertes']}")
