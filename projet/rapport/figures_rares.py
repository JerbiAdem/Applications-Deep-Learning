"""Figures de la section « défauts rares » du rapport, depuis les sauvegardes versionnées (validation, 3 graines).

Lancer `uv run python -m projet.rapport.figures_rares` : écrit projet/rapport/figures/fig_rares_*.png, insérées dans projet/rapport/rapport.docx.
Rien n'est réentraîné ; seuls les essais de projet/cache/essais_yolo/ et les jeux de rares/solutions.py sont lus.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.rares.reduction import tirer_rares
from projet.rares.solutions import K_RARE, preparer_solution

SORTIE = Path(__file__).resolve().parent / "figures"
SORTIE.mkdir(parents=True, exist_ok=True)
E = config.ESSAIS_YOLO
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
BLEU, ORANGE = "#257de0", "#f47230"
TXT, TXT2, GRILLE = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False})


def lire(f):
    return json.loads((E / f).read_text(encoding="utf-8"))


complet = [lire("A.json"), lire("yolo_complet_g1.json"), lire("yolo_complet_g2.json")]
cond = {"Complet\n(180 images)": complet}
noms = {"base": "Réduit\n(15 images)", "surech": "Suréchant.", "augm": "Augmentation", "copypaste": "Copier-coller"}
for s, n in noms.items():
    cond[n] = [lire(f"scratches15_{s}_g{g}.json") for g in range(3)]


def enregistrer(fig, nom):
    for ext in ("png",):
        fig.savefig(SORTIE / f"{nom}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---- Figure 1 : AP scratches par condition, points = graines, trait = moyenne ----
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, (n, ess) in enumerate(cond.items()):
    v = [e["ap50_par_classe"]["scratches"] for e in ess]
    m, sd = statistics.mean(v), statistics.stdev(v)
    ax.plot([i - 0.25, i + 0.25], [m, m], color=BLEU, lw=2, solid_capstyle="round", zorder=3)
    ax.vlines(i, m - sd, m + sd, color=BLEU, lw=1, alpha=0.6, zorder=2)
    ax.scatter([i - 0.12, i, i + 0.12], v, s=36, color=BLEU, edgecolor="white", linewidth=1.5, zorder=4)
    ax.text(i, max(v) + 0.025, f"{m:.3f}", ha="center", va="bottom", color=TXT, fontsize=9)
ax.axhline(statistics.mean(e["ap50_par_classe"]["scratches"] for e in cond["Réduit\n(15 images)"]),
           color=TXT2, lw=1, ls=(0, (3, 3)), zorder=1)
ax.set_xticks(range(len(cond)), list(cond))
ax.set_ylabel("Précision de détection des rayures\n(AP@0.5, validation)")
ax.set_ylim(0.4, 1.0)
ax.yaxis.grid(True, color=GRILLE, lw=0.8)
ax.set_axisbelow(True)
ax.text(len(cond) - 0.5, 0.735, "niveau sans solution", color=TXT2, fontsize=8, ha="right", va="bottom")
ax.set_title("Rayures : ce que coûte la rareté et ce que les solutions regagnent", loc="left", color=TXT, fontsize=11)
fig.text(0.0, -0.04, "Points : les 3 graines ; trait : moyenne ; barre verticale : ± écart-type.",
         color=TXT2, fontsize=8)
enregistrer(fig, "fig_rares_ap_scratches")

# ---- Figure 2 : AP par classe, complet contre réduit (le score global cache la perte) ----
fig, ax = plt.subplots(figsize=(6.4, 3.2))
largeur = 0.36
for j, (n, ess, coul) in enumerate([("Complet", complet, BLEU), ("Réduit (15 images de rayures)",
                                                                   cond["Réduit\n(15 images)"], ORANGE)]):
    moy = [statistics.mean(e["ap50_par_classe"][c] for e in ess) for c in CLASSES]
    moy.append(statistics.mean(e["map50"] for e in ess))
    xs = [k + (j - 0.5) * (largeur + 0.02) for k in range(len(moy))]
    ax.bar(xs, moy, width=largeur, color=coul, label=n, edgecolor="white", linewidth=2)
    ax.text(xs[5], moy[5] + 0.015, f"{moy[5]:.2f}", ha="center", fontsize=8, color=TXT)
    ax.text(xs[6], moy[6] + 0.015, f"{moy[6]:.2f}", ha="center", fontsize=8, color=TXT)
ax.set_xticks(range(7), ["crazing", "inclusion", "patches", "pitted\nsurface", "rolled-in\nscale",
                         "scratches", "Global\n(mAP)"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("AP@0.5 (validation, moyenne 3 graines)")
ax.yaxis.grid(True, color=GRILLE, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.15), ncol=2, fontsize=9)
enregistrer(fig, "fig_rares_par_classe")

# ---- Figure 3 : exemples d'images fabriquées par les solutions (graine 0) ----
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

N = 5
lignes = []
d = preparer_solution(0, "augm").parent
rares = tirer_rares(0)[:N]
lignes.append(("15 images\nd'origine", [d/"images/train"/f"{n}.jpg" for n in rares]))
aj = json.loads((d/"variante.json").read_text())["ajouts"]
lignes.append(("Augmentation", [d/"images/train"/f"{a['nom']}.jpg" for a in aj[:: len(aj)//N][:N]]))
d2 = preparer_solution(0, "copypaste").parent
aj2 = json.loads((d2/"variante.json").read_text())["ajouts"]
lignes.append(("Copier-coller", [d2/"images/train"/f"{a['nom']}.jpg" for a in aj2[:: len(aj2)//N][:N]]))
fig, axes = plt.subplots(len(lignes), N, figsize=(N*1.45, len(lignes)*1.5))
for r, (titre, imgs) in enumerate(lignes):
    for c, im in enumerate(imgs):
        ax = axes[r, c]; ax.imshow(Image.open(im).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        b, k = tp.lire_annotations(im)
        for (x1, y1, x2, y2), kk in zip(b, k):
            if int(kk) == K_RARE:
                ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec="#ec4647", lw=1.2))
    axes[r, 0].set_ylabel(titre, rotation=0, ha="right", va="center", fontsize=9, color="#191919")
fig.text(0.0, -0.01, "Graine 0 ; cadre rouge : rayure annotée. Le copier-coller pose une rayure découpée sur une tôle d'un autre type.",
         fontsize=7, color="#666666")
plt.subplots_adjust(wspace=0.04, hspace=0.06)
for ext in ("png",):
    fig.savefig(SORTIE/f"fig_rares_solutions_apercu.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print("figures :", sorted(p.name for p in SORTIE.glob("fig_rares_*.png")))
