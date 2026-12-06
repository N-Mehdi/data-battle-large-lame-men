"""Question 5 du sujet : incohérences dans la classification fournie.

    PYTHONPATH=src python -m nacre.taxo.incoherences --racine <...>/dataset_etudiants \\
        --preds classe=R54 ordre=R56 famille=R75 genre=R77

Deux contrôles indépendants, aucun ne modifie les étiquettes :
1. Référentiel : chaque nom du tableau est comparé à WoRMS (World Register of Marine Species), consulté le
   4 déc. 2026. La table REFERENTIEL ci-dessous recopie ce qui a été lu, avec l'adresse de la fiche.
2. Modèle : pour chaque coquillage, la probabilité que le modèle donne à son étiquette quand son lot entier est
   retiré de l'entraînement (prédictions hors-pli du juge). Une étiquette qui sort de l'ensemble conforme à 90 %
   est « à vérifier ». Attention : un désaccord peut venir d'un lot atypique (acquisition) autant que d'une
   étiquette fausse ; c'est une liste de priorités pour l'expert, pas un verdict.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nacre.data import INCONNU, NIVEAUX, charger_tableau, table_individus
from nacre.eval.conforme import colonnes_probas, hors_lot

W = "https://www.marinespecies.org/aphia.php?p=taxdetails&id="
# (niveau, nom dans le tableau) -> (constat, nom accepté par WoRMS, conséquence pour l'étude, source)
REFERENTIEL = {
    ("ordre", "Pteriida"): (
        "ordre non accepté", "Ostreida",
        "les Pinctada (lots 4 et 9) et le coquillage étiqueté Ostreida (20_1) sont dans le même ordre : « Pteriida » contre "
        "« Ostreida » n'est pas une frontière taxonomique", W + "212"),
    ("ordre", "Veneroida"): ("ancienne graphie", "Venerida", "même groupe, nom à mettre à jour", W + "243"),
    ("ordre", "Unionoida"): ("ancienne graphie", "Unionida", "même groupe, nom à mettre à jour", W + "571967"),
    ("famille", "Pteriidae"): (
        "famille révisée pour Pinctada", "Margaritidae",
        "WoRMS range Pinctada dans Margaritidae (fiche modifiée en juin 2026) ; la littérature dit encore Pteriidae",
        W + "138396"),
    ("genre", "Trochus"): (
        "genre révisé pour l'espèce niloticus", "Rochia (Rochia nilotica)",
        "l'espèce a changé de genre et de famille (Tegulidae, pas Trochidae)", W + "1251282"),
    ("famille", "Trochidae"): (
        "famille à vérifier selon le genre", "Tegulidae pour Rochia nilotica ; Trochidae pour Monodonta",
        "le lot 12 (Trochus niloticus) passe en Tegulidae ; Monodonta (20_3) reste en Trochidae", W + "1251282"),
}
# Remarques de structure qui ne dépendent pas d'un nom précis.
NATURE = [
    ("Anomia (20_2)", "coquille décrite comme calcite foliée, pas comme nacre (Checa 2018, Frontiers in Marine Science)",
     "ce coquillage n'est peut-être pas une nacre au sens strict : à confirmer avec les organisateurs"),
    ("Veneridae (lot 11)", "microstructures décrites comme prismatiques composites et lamellaires croisées ; pas de mention de nacre trouvée",
     "non vérifié ; cinq coquillages d'un seul lot, donc non évaluables par lot de toute façon"),
]


def referentiel(ind: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for (niveau, nom), (constat, accepte, consequence, source) in REFERENTIEL.items():
        concernes = ind[ind[niveau].astype(str) == nom]
        if len(concernes):
            lignes.append(dict(controle="référentiel WoRMS", niveau=niveau, nom_tableau=nom, constat=constat, nom_accepte=accepte,
                               coquillages=" ".join(concernes["id_ind"]), n=len(concernes), consequence=consequence, source=source))
    # épithète d'espèce portée par plusieurs genres
    connus = ind[ind["espece"].astype(str) != INCONNU]
    for esp, sous in connus.groupby("espece"):
        genres = sorted(sous["genre"].astype(str).unique())
        if len(genres) > 1:
            lignes.append(dict(controle="structure du tableau", niveau="espece", nom_tableau=esp, constat="épithète portée par plusieurs genres",
                               nom_accepte=" ; ".join(f"{g} {esp}" for g in genres), coquillages=" ".join(sous["id_ind"]), n=len(sous),
                               consequence="l'espèce ne se lit qu'avec le genre (binôme) : sinon deux animaux différents ont la même étiquette",
                               source=""))
    # niveaux manquants au milieu d'un chemin
    for niveau in NIVEAUX[1:]:
        sous = ind[ind[niveau].astype(str) == INCONNU]
        if len(sous):
            lignes.append(dict(controle="structure du tableau", niveau=niveau, nom_tableau=INCONNU, constat="niveau non renseigné",
                               nom_accepte="", coquillages=" ".join(sous["id_ind"]), n=len(sous),
                               consequence="ces coquillages ne servent ni à l'entraînement ni à l'évaluation de ce niveau", source=""))
    for quoi, constat, consequence in NATURE:
        lignes.append(dict(controle="nature du matériau", niveau="", nom_tableau=quoi, constat=constat, nom_accepte="", coquillages="",
                           n=0, consequence=consequence, source="https://www.frontiersin.org/articles/10.3389/fmars.2018.00353/full"))
    return pd.DataFrame(lignes)


def a_verifier(preds: dict[str, pd.DataFrame], alpha: float = 0.10) -> pd.DataFrame:
    """Coquillages dont l'étiquette sort de l'ensemble conforme hors-lot, ou dont le taxon est inconnu du modèle."""
    lignes = []
    for niveau, d in preds.items():
        h = hors_lot(d, alpha).set_index("id_ind")
        cols = colonnes_probas(d)
        for _, r in d.iterrows():
            p_vrai = r.get(f"p_{r['vrai']}", float("nan"))
            c = h.loc[r["id_ind"]]
            if r["evalue"] and c["couvert"] and r["vrai"] == r["predit"]:
                continue
            motif = ("taxon présent dans un seul lot : le modèle ne peut pas le reconnaître quand ce lot est retiré" if not r["evalue"]
                     else "étiquette hors de l'ensemble conforme à 90 %" if not c["couvert"]
                     else "étiquette dans l'ensemble, mais un autre taxon est jugé plus probable")
            autres = sorted(((r[k], k[2:]) for k in cols if k[2:] != r["vrai"]), reverse=True)[:2]
            lignes.append(dict(id_ind=r["id_ind"], lot=r["lot"], niveau=niveau, etiquette=r["vrai"], proba_etiquette=p_vrai,
                               predit=r["predit"], proba_predit=r["proba_max"], ensemble_90=c["ensemble"], motif=motif,
                               voisins=" ; ".join(f"{t} {v:.2f}" for v, t in autres)))
    out = pd.DataFrame(lignes)
    return out.sort_values(["niveau", "proba_etiquette"]).reset_index(drop=True) if len(out) else out


def confusions(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Qui est confondu avec qui, par lot (tous les coquillages, y compris les taxons d'un seul lot)."""
    lignes = []
    for niveau, d in preds.items():
        t = d.groupby(["vrai", "predit"]).size().rename("n").reset_index()
        lignes.append(t.assign(niveau=niveau, evalue=t["vrai"].map(d.groupby("vrai")["evalue"].first())))
    return pd.concat(lignes)[["niveau", "vrai", "predit", "n", "evalue"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--preds", nargs="+", required=True)
    p.add_argument("--dossier", type=Path, default=Path("reports/preds"))
    p.add_argument("--sortie", type=Path, default=Path("reports"))
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    preds = {i.split("=")[0]: pd.read_csv(a.dossier / f"{i.split('=')[1]}.csv") for i in a.preds
             if not i.startswith("espece=")}  # espèce : un lot par espèce, pas de prédiction hors-lot
    ref, ver, conf = referentiel(ind), a_verifier(preds), confusions(preds)
    ind.to_csv(a.sortie / "individus.csv", index=False)
    ref.to_csv(a.sortie / "incoherences_referentiel.csv", index=False)
    ver.to_csv(a.sortie / "incoherences_modele.csv", index=False)
    conf.to_csv(a.sortie / "confusions.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(ref[["controle", "niveau", "nom_tableau", "constat", "nom_accepte", "n"]].to_string(index=False))
    print(ver.to_string(index=False))
    print(conf.to_string(index=False))


if __name__ == "__main__":
    main()
