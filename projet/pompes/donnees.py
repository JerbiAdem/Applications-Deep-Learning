"""Partie 3, pompes (SKAB) : chargement des enregistrements et découpage par expérience, jamais aléatoire.

Toutes les étapes des pompes (référence, autoencodeur, évaluation) passent par decouper() : elles voient donc
exactement les mêmes données d'entraînement, de validation et de test.

Lancer `uv run python -m projet.pompes.donnees` affiche le découpage et vérifie qu'il est propre.
"""
import numpy as np
import pandas as pd

from projet import config  # noqa: F401  avant tp_utils : config ajoute outils/ au chemin de Python
import tp_utils as tp

# Les 8 capteurs de la pompe : ce sont les seules colonnes données aux modèles. « anomaly » et « changepoint »
# sont des étiquettes : si l'une d'elles entrait dans les entrées, le modèle lirait la réponse (fuite).
CAPTEURS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature", "Thermocouple",
            "Voltage", "Volume Flow RateRMS"]
GROUPES = ("valve1", "valve2", "other")

# --------------------------------------------------------------------------------------------------------------
# Découpage, décidé le 16/12. Les 34 expériences ont été enregistrées sur trois jours (8 février, 1er mars,
# 9 mars) et contiennent chacune une seule période anormale.
# - Entraînement (le « normal ») : anomaly-free, enregistré le 8 février, plus le début normal (avant la première
#   anomalie) de la première expérience des deux autres jours. Le modèle voit ainsi le fonctionnement normal des
#   trois jours, et une dérive des capteurs d'un jour à l'autre ne déclenchera pas d'alerte à elle seule.
#   Ces deux expériences ne servent ensuite ni en validation ni en test.
# - Validation et test : pour chaque jour et chaque type de panne, la première moitié des expériences, dans
#   l'ordre du temps, va en validation, la seconde en test. Les deux parties contiennent les mêmes types de panne,
#   et le test vient toujours après la validation. Résultat : 16 expériences de chaque côté.
# --------------------------------------------------------------------------------------------------------------
# Les noms reprennent le fichier SKAB : « other_05 » est other/5.csv, « valve1_00 » est valve1/0.csv.
DEBUTS_TRAIN = ["other_01", "valve1_00"]
EXP_VAL = (["other_05", "other_06", "other_07", "other_08", "other_09"]                # 8 février
           + ["other_02"]                                                            # 1er mars
           + [f"valve1_{i:02d}" for i in range(1, 9)] + ["valve2_00", "valve2_01"])   # 9 mars
EXP_TEST = (["other_10", "other_11", "other_12", "other_13", "other_14"]               # 8 février
            + ["other_03", "other_04"]                                               # 1er mars
            + [f"valve1_{i:02d}" for i in range(9, 16)] + ["valve2_02", "valve2_03"])  # 9 mars


def charger_skab_nomme():
    """Charge SKAB et renvoie (normal, experiences).

    normal : le DataFrame anomaly-free, avec une colonne anomaly à 0 pour avoir les mêmes colonnes que le reste.
    experiences : {nom : DataFrame}, rangés par date de début. Le nom reprend le fichier SKAB d'origine, pour
    citer les expériences sans se tromper dans le rapport : « valve1_00 » est valve1/0.csv, « other_05 » est
    other/5.csv. Attention, les fichiers other commencent à 1.csv, alors que valve1 et valve2 commencent à 0.csv.
    Les numéros des fichiers ne suivent pas le temps (other_01 à other_04 datent du 1er mars, other_05 à other_14
    du 8 février), d'où le tri.
    Chaque DataFrame garde datetime, les 8 capteurs et anomaly ; changepoint est retiré, car on ne s'en sert pas.
    datetime et anomaly restent pour le découpage et l'évaluation, mais les modèles ne doivent recevoir que
    df[CAPTEURS] : sinon ils liraient l'étiquette.
    """
    brut = tp.charger_skab()
    colonnes = ["datetime"] + CAPTEURS + ["anomaly"]

    normal = brut["anomaly-free"][["datetime"] + CAPTEURS].copy()
    normal["anomaly"] = 0

    experiences = {}
    for groupe in GROUPES:
        premier = 1 if groupe == "other" else 0  # numéro du premier fichier du groupe (other/1.csv, valve1/0.csv)
        for i, df in enumerate(brut[groupe], start=premier):
            # Deux chiffres dans le nom : l'ordre alphabétique suit alors l'ordre des numéros.
            experiences[f"{groupe}_{i:02d}"] = df[colonnes].reset_index(drop=True)
    experiences = dict(sorted(experiences.items(), key=lambda paire: paire[1]["datetime"].iloc[0]))
    return normal, experiences


def debut_normal(df):
    """Les lignes d'une expérience avant sa première anomalie (fonctionnement normal)."""
    premiere = int(df["anomaly"].values.argmax())
    return df.iloc[:premiere].reset_index(drop=True)


def _instants(segments):
    """Ensemble des instants (datetime) couverts par un dict {nom : DataFrame}."""
    return set().union(*(set(df["datetime"]) for df in segments.values()))


def _retirer_instants(segments, instants):
    """Retire de chaque DataFrame les lignes dont l'instant figure dans `instants`."""
    return {nom: df[~df["datetime"].isin(instants)].reset_index(drop=True) for nom, df in segments.items()}


def decouper(avec_test=False):
    """Renvoie {"train": {...}, "val": {...}} et, si avec_test, "test" : chaque partie est un dict {nom : DataFrame}.

    Les segments restent séparés (on ne les met pas bout à bout) : les fenêtres glissantes se découperont à
    l'intérieur de chaque segment, jamais à cheval sur deux enregistrements.

    Recouvrements : certains fichiers SKAB partagent des secondes identiques. Les 572 dernières secondes
    d'anomaly-free sont le début d'other_05 (validation), et other_02 (validation) et other_03 (test) ont
    120 secondes en commun. On retire ces instants de l'entraînement s'ils sont en validation ou en test, et de la
    validation s'ils sont en test : aucune seconde n'est dans deux parties, et le test reste entier.

    avec_test=True est réservé à test_final.py : le test n'est lu qu'une fois, à la fin. Sans ce drapeau, on ne
    lit du test que ses instants, pour les retirer des autres parties, jamais ses valeurs ni ses étiquettes.
    """
    normal, experiences = charger_skab_nomme()
    _verifier_listes(experiences)

    train = {"anomaly-free": normal}
    for nom in DEBUTS_TRAIN:
        train[f"{nom}_debut"] = debut_normal(experiences[nom])
    val = {nom: experiences[nom] for nom in EXP_VAL}
    test = {nom: experiences[nom] for nom in EXP_TEST}

    # Une seconde présente dans deux parties : on la garde dans la partie lue le plus tard (test, puis validation).
    instants_test = _instants(test)
    val = _retirer_instants(val, instants_test)
    train = _retirer_instants(train, instants_test | _instants(val))

    parties = {"train": train, "val": val, "test": test}
    _verifier_parties(parties)
    if not avec_test:
        del parties["test"]
    return parties


def _verifier_listes(experiences):
    """Chaque expérience est dans exactement une liste, et toutes les expériences sont placées."""
    placees = DEBUTS_TRAIN + EXP_VAL + EXP_TEST
    doublons = sorted({nom for nom in placees if placees.count(nom) > 1})
    oubliees = sorted(set(experiences) - set(placees))
    inconnues = sorted(set(placees) - set(experiences))
    if doublons or oubliees or inconnues:
        raise ValueError(f"Découpage SKAB incohérent : doublons {doublons}, non placées {oubliees}, "
                         f"inconnues {inconnues}.")


def _verifier_parties(parties):
    """Contrôles après découpage : un entraînement sans anomalie, et aucune seconde dans deux parties."""
    for nom, df in parties["train"].items():
        if df["anomaly"].any():
            raise ValueError(f"Le segment d'entraînement {nom} contient des anomalies.")
    noms = list(parties)
    for i, a in enumerate(noms):
        for b in noms[i + 1:]:
            communs = _instants(parties[a]) & _instants(parties[b])
            if communs:
                raise ValueError(f"{len(communs)} instant(s) à la fois en {a} et en {b}.")
    # Après le retrait des recouvrements, chaque expérience de validation doit encore contenir son anomalie.
    for nom, df in parties["val"].items():
        if not df["anomaly"].any():
            raise ValueError(f"L'expérience de validation {nom} n'a plus d'anomalie.")


def recaler(segments, secondes):
    """Retire à chaque segment la moyenne de ses `secondes` premières secondes, capteur par capteur.

    Pourquoi : le 9 mars, la pompe tourne à un autre régime que le 8 février (accéléromètres, courant et débit
    autour de -3,3 écarts-types) et la température baisse tout au long de la journée. Sans recalage, toute la
    journée du 9 mars paraît anormale. En service, cela revient à étalonner le capteur au démarrage de chaque
    essai, avant de surveiller : c'est causal, on n'utilise que le passé.
    Hypothèse : chaque essai commence en fonctionnement normal. Dans SKAB, la première anomalie arrive au plus tôt
    104 s après le début (other_02, fichier other/2.csv), donc 30 s d'étalonnage restent dans la partie normale.
    secondes=0 : pas de recalage.
    """
    if not secondes:
        return segments
    recales = {}
    for nom, df in segments.items():
        df = df.copy()
        df[CAPTEURS] = df[CAPTEURS] - df[CAPTEURS].iloc[:secondes].mean()
        recales[nom] = df
    return recales


def statistiques(train, recalage=0):
    """Moyenne et écart-type de chaque capteur, calculés sur l'entraînement SEUL (après recalage éventuel).

    Ils servent ensuite tels quels pour la validation et le test : les calculer sur toutes les données ferait
    entrer de l'information du test dans le modèle. Le dict renvoyé garde aussi la durée de recalage, pour que
    fenetres() applique exactement la même préparation à toutes les parties.
    """
    tout = pd.concat(recaler(train, recalage).values())[CAPTEURS]
    # Un capteur constant à l'entraînement aurait un écart-type nul : on évite la division par zéro.
    return {"moyenne": tout.mean().to_numpy(), "ecart": np.maximum(tout.std().to_numpy(), 1e-6),
            "recalage": recalage}


def fenetres(segments, taille, stats, pas=1):
    """Fenêtres glissantes de `taille` secondes, découpées à l'intérieur de chaque segment, et normalisées.

    La fenêtre qui se termine à l'instant t ne contient que t et le passé : c'est ce dont dispose la surveillance
    en service, au moment de décider s'il faut alerter. Son étiquette est donc celle de l'instant t.

    Renvoie un dict :
    - X : (n, taille, 8), les capteurs recalés puis normalisés avec les statistiques de l'entraînement ;
    - y : (n,), 1 si l'instant t est anormal ;
    - segment : (n,), le nom du segment de chaque fenêtre ;
    - t : (n,), la position de l'instant t dans son segment (en secondes depuis son début).
    segment et t servent à l'analyse expérience par expérience (délai avant la première alerte).
    """
    X, y, noms, positions = [], [], [], []
    for nom, df in recaler(segments, stats["recalage"]).items():
        valeurs = (df[CAPTEURS].to_numpy() - stats["moyenne"]) / stats["ecart"]
        if len(valeurs) < taille:
            continue  # segment plus court qu'une fenêtre : rien à découper
        X.append(tp.fenetres_glissantes(valeurs, taille, pas))
        fins = np.arange(taille - 1, len(valeurs), pas)  # dernier instant de chaque fenêtre
        y.append(df["anomaly"].to_numpy()[fins])
        noms.append(np.full(len(fins), nom))
        positions.append(fins)
    return {"X": np.concatenate(X).astype(np.float32), "y": np.concatenate(y).astype(int),
            "segment": np.concatenate(noms), "t": np.concatenate(positions)}


if __name__ == "__main__":
    parties = decouper(avec_test=True)

    # Entraînement et validation : une ligne par segment.
    for partie in ("train", "val"):
        print(f"\n{partie} : {len(parties[partie])} segments, {sum(len(df) for df in parties[partie].values())} s")
        for nom, df in parties[partie].items():
            debut_anomalie = int(df["anomaly"].values.argmax()) if df["anomaly"].any() else "-"
            print(f"  {nom:<18} {df['datetime'].iloc[0]}  {len(df):>5} s  anomalie {df['anomaly'].mean():>4.0%}"
                  f"  début de l'anomalie à {debut_anomalie} s")
    # Test : seulement sa taille. Ses valeurs ne sont regardées qu'une fois, par test_final.py.
    print(f"\ntest : {len(parties['test'])} expériences, {sum(len(df) for df in parties['test'].values())} s")
    print("\nDécoupage vérifié : aucune seconde dans deux parties, entraînement sans anomalie.")
