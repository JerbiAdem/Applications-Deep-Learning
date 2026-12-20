"""Données SKAB des pompes : chargement et découpage train / val / test par expérience.

uv run python -m projet.pompes.donnees   (affiche le découpage)
"""
import numpy as np
import pandas as pd

from projet import config  # noqa: F401  avant tp_utils : config ajoute outils/ au chemin
import tp_utils as tp

# entrées des modèles (anomaly c'est l'étiquette)
CAPTEURS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature", "Thermocouple",
            "Voltage", "Volume Flow RateRMS"]
GROUPES = ("valve1", "valve2", "other")

# --------------------------------------------------------------------------------------------------------------
# Découpage (fait le 16/12) : 34 expériences sur 3 jours (8 février, 1er mars, 9 mars)
# train = anomaly-free + le début normal de la 1re expérience des 2 autres jours
# val / test = pour chaque jour, 1re moitié des expériences en val et 2e moitié en test (16 et 16)
# --------------------------------------------------------------------------------------------------------------
# « other_05 » = other/5.csv, « valve1_00 » = valve1/0.csv
DEBUTS_TRAIN = ["other_01", "valve1_00"]
EXP_VAL = (["other_05", "other_06", "other_07", "other_08", "other_09"]                # 8 février
           + ["other_02"]                                                            # 1er mars
           + [f"valve1_{i:02d}" for i in range(1, 9)] + ["valve2_00", "valve2_01"])   # 9 mars
EXP_TEST = (["other_10", "other_11", "other_12", "other_13", "other_14"]               # 8 février
            + ["other_03", "other_04"]                                               # 1er mars
            + [f"valve1_{i:02d}" for i in range(9, 16)] + ["valve2_02", "valve2_03"])  # 9 mars


def charger_skab_nomme():
    """Charge SKAB : anomaly-free et {nom : DataFrame} triés par date."""
    brut = tp.charger_skab()
    colonnes = ["datetime"] + CAPTEURS + ["anomaly"]

    normal = brut["anomaly-free"][["datetime"] + CAPTEURS].copy()
    normal["anomaly"] = 0

    experiences = {}
    for groupe in GROUPES:
        premier = 1 if groupe == "other" else 0  # other/1.csv, valve1/0.csv
        for i, df in enumerate(brut[groupe], start=premier):
            # 2 chiffres pour que l'ordre alphabétique suive les numéros
            experiences[f"{groupe}_{i:02d}"] = df[colonnes].reset_index(drop=True)
    experiences = dict(sorted(experiences.items(), key=lambda paire: paire[1]["datetime"].iloc[0]))
    return normal, experiences


def debut_normal(df):
    """Les lignes avant la première anomalie."""
    premiere = int(df["anomaly"].values.argmax())
    return df.iloc[:premiere].reset_index(drop=True)


def _instants(segments):
    """Tous les instants (datetime) d'un dict de DataFrames."""
    return set().union(*(set(df["datetime"]) for df in segments.values()))


def _retirer_instants(segments, instants):
    """Enlève les lignes dont l'instant est dans `instants`."""
    return {nom: df[~df["datetime"].isin(instants)].reset_index(drop=True) for nom, df in segments.items()}


def decouper(avec_test=False):
    """Découpe en train / val (et test si avec_test=True, seulement dans test_final.py).
    Les secondes en double entre deux fichiers sont enlevées de la partie lue en premier."""
    normal, experiences = charger_skab_nomme()
    _verifier_listes(experiences)

    train = {"anomaly-free": normal}
    for nom in DEBUTS_TRAIN:
        train[f"{nom}_debut"] = debut_normal(experiences[nom])
    val = {nom: experiences[nom] for nom in EXP_VAL}
    test = {nom: experiences[nom] for nom in EXP_TEST}

    # une seconde en double reste dans le test, puis dans la validation
    instants_test = _instants(test)
    val = _retirer_instants(val, instants_test)
    train = _retirer_instants(train, instants_test | _instants(val))

    parties = {"train": train, "val": val, "test": test}
    _verifier_parties(parties)
    if not avec_test:
        del parties["test"]
    return parties


def _verifier_listes(experiences):
    """Chaque expérience est dans une seule liste et aucune n'est oubliée."""
    placees = DEBUTS_TRAIN + EXP_VAL + EXP_TEST
    doublons = sorted({nom for nom in placees if placees.count(nom) > 1})
    oubliees = sorted(set(experiences) - set(placees))
    inconnues = sorted(set(placees) - set(experiences))
    if doublons or oubliees or inconnues:
        raise ValueError(f"Découpage SKAB incohérent : doublons {doublons}, non placées {oubliees}, "
                         f"inconnues {inconnues}.")


def _verifier_parties(parties):
    """Pas d'anomalie dans le train, pas de seconde dans deux parties."""
    for nom, df in parties["train"].items():
        if df["anomaly"].any():
            raise ValueError(f"Le segment d'entraînement {nom} contient des anomalies.")
    noms = list(parties)
    for i, a in enumerate(noms):
        for b in noms[i + 1:]:
            communs = _instants(parties[a]) & _instants(parties[b])
            if communs:
                raise ValueError(f"{len(communs)} instant(s) à la fois en {a} et en {b}.")
    # chaque expérience de validation doit encore avoir son anomalie
    for nom, df in parties["val"].items():
        if not df["anomaly"].any():
            raise ValueError(f"L'expérience de validation {nom} n'a plus d'anomalie.")


def recaler(segments, secondes):
    """Enlève la moyenne des premières secondes de chaque essai (comme un étalonnage au démarrage).
    Sans ça le 9 mars paraît anormal en entier, la pompe tourne à un autre régime."""
    if not secondes:
        return segments
    recales = {}
    for nom, df in segments.items():
        df = df.copy()
        df[CAPTEURS] = df[CAPTEURS] - df[CAPTEURS].iloc[:secondes].mean()
        recales[nom] = df
    return recales


def statistiques(train, recalage=0):
    """Moyenne et écart-type de chaque capteur, calculés sur le train seulement."""
    tout = pd.concat(recaler(train, recalage).values())[CAPTEURS]
    # 1e-6 pour ne pas diviser par zéro si un capteur est constant
    return {"moyenne": tout.mean().to_numpy(), "ecart": np.maximum(tout.std().to_numpy(), 1e-6),
            "recalage": recalage}


def fenetres(segments, taille, stats, pas=1):
    """Fenêtres glissantes normalisées. L'étiquette d'une fenêtre est celle de son dernier instant."""
    X, y, noms, positions = [], [], [], []
    for nom, df in recaler(segments, stats["recalage"]).items():
        valeurs = (df[CAPTEURS].to_numpy() - stats["moyenne"]) / stats["ecart"]
        if len(valeurs) < taille:
            continue  # segment trop court
        X.append(tp.fenetres_glissantes(valeurs, taille, pas))
        fins = np.arange(taille - 1, len(valeurs), pas)  # dernier instant de chaque fenêtre
        y.append(df["anomaly"].to_numpy()[fins])
        noms.append(np.full(len(fins), nom))
        positions.append(fins)
    return {"X": np.concatenate(X).astype(np.float32), "y": np.concatenate(y).astype(int),
            "segment": np.concatenate(noms), "t": np.concatenate(positions)}


if __name__ == "__main__":
    parties = decouper(avec_test=True)

    for partie in ("train", "val"):
        print(f"\n{partie} : {len(parties[partie])} segments, {sum(len(df) for df in parties[partie].values())} s")
        for nom, df in parties[partie].items():
            debut_anomalie = int(df["anomaly"].values.argmax()) if df["anomaly"].any() else "-"
            print(f"  {nom:<18} {df['datetime'].iloc[0]}  {len(df):>5} s  anomalie {df['anomaly'].mean():>4.0%}"
                  f"  début de l'anomalie à {debut_anomalie} s")
    # pour le test on affiche juste la taille
    print(f"\ntest : {len(parties['test'])} expériences, {sum(len(df) for df in parties['test'].values())} s")
    print("\nDécoupage vérifié : aucune seconde dans deux parties, entraînement sans anomalie.")
