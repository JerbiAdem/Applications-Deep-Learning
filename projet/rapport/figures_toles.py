"""Figure de la section « tôles » du rapport : quatre tôles de VALIDATION, défauts annotés et boîtes de YOLO.

Lancer `uv run python -m projet.rapport.figures_toles` : écrit projet/rapport/figures/fig_toles_exemples.png.
YOLO de la graine 0 (projet/modeles/yolo_complet.pt) à son seuil du coût minimal (toles_evaluation.json). Le test
n'est jamais lu ici.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from projet import config  # avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp
from projet.toles import evaluation
from projet.toles.donnees import preparer_yolo

SORTIE = Path(__file__).resolve().parent / "figures"
VERT, ORANGE, TXT = "#2fa84f", "#f47230", "#191919"
# Deux classes bien détectées, puis les deux plus faibles (défauts diffus).
CLASSES = ["scratches", "patches", "rolled-in_scale", "crazing"]

seuils = json.loads((config.CACHE / "toles_evaluation.json").read_text(encoding="utf-8"))
seuil = seuils["yolo"]["yolo_complet"]["seuil"]["seuil"]
images_val = tp.lister_images(preparer_yolo("complet").parent, "val")
choix = [next(p for p in images_val if p.stem.startswith(c) and p.stem[len(c)] == "_") for c in CLASSES]
predictions = evaluation.predire_yolo("yolo_complet", choix)

fig, axes = plt.subplots(1, 4, figsize=(10, 3.0))
for ax, image, (boites, scores, classes), nom in zip(axes, choix, predictions, CLASSES):
    ax.imshow(Image.open(image).convert("L"), cmap="gray")
    vraies, _ = tp.lire_annotations(image)
    for b in vraies:
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=VERT, lw=2, ls="--"))
    gardees = scores >= seuil
    for b in boites[gardees]:
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=ORANGE, lw=1.6))
    ax.set_title(f"{nom}\n{len(vraies)} défaut(s), {int(gardees.sum())} boîte(s) YOLO", fontsize=9, color=TXT)
    ax.axis("off")
fig.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec=VERT, lw=2, ls="--"),
                    Rectangle((0, 0), 1, 1, fill=False, ec=ORANGE, lw=1.6)],
           labels=["défaut annoté", f"boîte de YOLO (seuil {seuil:.2f})"], loc="lower center", ncol=2,
           frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(SORTIE / "fig_toles_exemples.png", dpi=200, bbox_inches="tight")
print("écrit :", SORTIE / "fig_toles_exemples.png", [p.name for p in choix])
