"""Autoencodeur des pompes (comme au TD 3).

Il apprend à reconstruire le normal : une fenêtre anormale se reconstruit mal, son erreur est grande.
On compare une Conv1D et un LSTM avec l'AP sur la validation.

uv run python -m projet.pompes.autoencodeur
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from projet import config
from projet.pompes import donnees
from projet.pompes.reference import DEBUT_EVALUATION
import tp_utils as tp  # après projet : config ajoute outils/ au chemin

FICHIER_RETENU = config.CACHE / "pompes_autoencodeur.json"
FICHIER_POIDS = config.MODELES / "pompes_autoencodeur.pt"
FICHIER_TABLEAU = config.SORTIES / "pompes_autoencodeur_validation.csv"

EPOQUES = 30
# tailles multiples de 4 car la Conv1D divise puis remultiplie la longueur par 4
GRILLE = [("Conv1D", 16), ("Conv1D", 32), ("Conv1D", 60), ("LSTM", 16), ("LSTM", 32)]
assert max(taille for _, taille in GRILLE) <= DEBUT_EVALUATION + 1
RECALAGES = (0, 30)  # comme dans reference.py


class AutoencodeurConv(nn.Module):
    """Autoencodeur convolutif du TD 3 (recopié)."""

    def __init__(self, canaux):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
            nn.Conv1d(32, 8, 3, padding=1))                             # code : 8 canaux
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),   # longueur multipliée par 2
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):                       # x : (lot, temps, canaux)
        code = self.encodeur(x.transpose(1, 2))  # Conv1d attend (lot, canaux, temps)
        return self.decodeur(code).transpose(1, 2)


class AutoencodeurLSTM(nn.Module):
    """L'encodeur résume la fenêtre dans son dernier état caché, le décodeur la redéroule."""

    def __init__(self, canaux, cache=32):
        super().__init__()
        self.encodeur = nn.LSTM(canaux, cache, batch_first=True)
        self.decodeur = nn.LSTM(cache, cache, batch_first=True)
        self.sortie = nn.Linear(cache, canaux)  # retour aux 8 capteurs

    def forward(self, x):                       # x : (lot, temps, canaux)
        _, (h, _) = self.encodeur(x)            # h = résumé de la fenêtre
        code = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)  # même résumé à chaque pas de temps
        sortie, _ = self.decodeur(code)
        return self.sortie(sortie)


def construire(architecture, graine=config.POMPES_GRAINE):
    """Nouveau modèle avec la graine fixée."""
    tp.fixer_graine(graine)
    canaux = len(donnees.CAPTEURS)
    return AutoencodeurConv(canaux) if architecture == "Conv1D" else AutoencodeurLSTM(canaux)


def scores(modele, X, taille_lot=2048):
    """Erreur de reconstruction de chaque fenêtre."""
    appareil = next(modele.parameters()).device
    modele.eval()
    resultats = []
    with torch.no_grad():
        for i in range(0, len(X), taille_lot):  # par lots pour la mémoire
            x = torch.as_tensor(X[i:i + taille_lot], dtype=torch.float32, device=appareil)
            resultats.append(((modele(x) - x) ** 2).mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(resultats)


def regler(parties):
    """Essaie toute la grille et calcule l'AP sur la validation."""
    lignes, modeles = [], {}
    for recalage, (architecture, taille) in [(r, g) for r in RECALAGES for g in GRILLE]:
        stats = donnees.statistiques(parties["train"], recalage)
        train = donnees.fenetres(parties["train"], taille, stats)
        val = donnees.fenetres(parties["val"], taille, stats)
        communs = val["t"] >= DEBUT_EVALUATION  # mêmes instants que la référence
        y = val["y"][communs]
        debut = time.perf_counter()
        modele, pertes = tp.entrainer_autoencodeur(construire(architecture), train["X"], epoques=EPOQUES)
        ap = average_precision_score(y, scores(modele, val["X"][communs]))
        modeles[(architecture, taille, recalage)] = (modele, pertes)
        lignes.append({"architecture": architecture, "recalage": recalage, "taille": taille, "ap_val": round(ap, 3),
                       "perte_finale_train": round(pertes[-1], 4), "part_anormale_val": round(y.mean(), 3),
                       "secondes": round(time.perf_counter() - debut)})
        print(f"{architecture:<7} recalage {recalage:>2} s  fenêtre {taille:>2} s  perte train {pertes[-1]:.4f}  AP val {ap:.3f}"
              f"  (hasard {y.mean():.3f}, {lignes[-1]['secondes']} s)")
    # à égalité on garde l'ordre de la grille
    tableau = pd.DataFrame(lignes).sort_values("ap_val", ascending=False, kind="stable", ignore_index=True)
    return tableau, modeles


def sauvegarder(modele, pertes, retenue):
    """Sauve les poids et la config retenue."""
    FICHIER_POIDS.parent.mkdir(exist_ok=True)
    torch.save({"etat": modele.state_dict(), "pertes": pertes}, FICHIER_POIDS)
    FICHIER_RETENU.parent.mkdir(exist_ok=True)
    FICHIER_RETENU.write_text(json.dumps(retenue, indent=1, ensure_ascii=False), encoding="utf-8")


def charger_retenu(parties, reentrainer=False):
    """Recharge les poids retenus (ou réentraîne si reentrainer=True)."""
    retenue = json.loads(FICHIER_RETENU.read_text(encoding="utf-8"))
    stats = donnees.statistiques(parties["train"], retenue["recalage"])
    modele = construire(retenue["architecture"])
    if reentrainer or not FICHIER_POIDS.exists():
        train = donnees.fenetres(parties["train"], retenue["taille"], stats)
        modele, pertes = tp.entrainer_autoencodeur(modele, train["X"], epoques=retenue["epoques"])
        sauvegarder(modele, pertes, retenue)
    else:
        modele.load_state_dict(torch.load(FICHIER_POIDS, map_location="cpu")["etat"])
    return modele.to(tp.appareil()).eval(), stats, retenue["taille"]


if __name__ == "__main__":
    parties = donnees.decouper()  # train et val seulement
    tableau, modeles = regler(parties)
    FICHIER_TABLEAU.parent.mkdir(exist_ok=True)
    tableau.to_csv(FICHIER_TABLEAU, index=False)

    meilleure = tableau.iloc[0]
    cle = (meilleure["architecture"], int(meilleure["taille"]), int(meilleure["recalage"]))
    retenue = {"architecture": cle[0], "taille": cle[1], "recalage": cle[2], "epoques": EPOQUES, "ap_val": float(meilleure["ap_val"]),
               "graine": config.POMPES_GRAINE}
    sauvegarder(*modeles[cle], retenue)
    print("\nClassement sur la validation :")
    print(tableau.to_string(index=False))
    print(f"\nRetenue : {retenue}")
