"""Banc « nouveau taxon possible » : le pipeline sait-il dire qu'un coquillage vient d'un taxon qu'il ne connaît pas ?

    PYTHONPATH=src python -m nacre.taxo.nouveau --racine …/dataset_etudiants --cache cache

Pour chaque coquillage étiqueté et chaque niveau (classe, ordre, genre), toujours SANS son lot dans la référence :
- situation « connu »   : son taxon existe dans d'autres lots de la référence ;
- situation « nouveau » : son taxon est absent de la référence, soit parce qu'il n'existait que dans son lot,
  soit parce qu'on en retire exprès tous les coquillages.
Deux signaux, calculés comme le fait le pipeline livré :
- le rang de nouveauté (`nacre.taxo.nouveaute`) : part des coquillages de référence au moins aussi isolés que lui,
  ressemblance mesurée hors de son lot. L'alerte se déclenche à rang <= SEUIL_NOUVEAU (0,10), seuil fixé avant ;
- la confiance du classifieur appris sur la même référence (probabilité de son taxon préféré), pour comparaison.
Sorties : reports/nouveau_taxon.csv (une ligne par coquillage, niveau, situation) et reports/nouveau_taxon_bilan.csv.
Aucun réglage : le seuil vient de la convention des 90 % déjà utilisée pour les ensembles conformes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import INCONNU, charger_tableau, table_individus
from nacre.eval import classifieur_defaut
from nacre.eval.juge import etiquettes

from .hierarchie import SEUIL_NOUVEAU, nouveaute

NIVEAUX_BANC = ("classe", "ordre", "genre")


def _confiance(meta, X, ref: pd.DataFrame, niveau: str, i: str) -> tuple[float, str]:
    """Probabilité du taxon préféré pour le coquillage i, classifieur appris sur la référence (taxons d'au moins 3 coquillages)."""
    lab, _ = etiquettes(ref, niveau)
    if lab.nunique() < 2:
        return float("nan"), ""
    ids = meta["id_ind"].astype(str).to_numpy()
    tr = np.isin(ids, lab.index.to_numpy())
    clf = classifieur_defaut().fit(X[tr], lab.reindex(ids[tr]).to_numpy())
    p = clf.predict_proba(X[ids == i]).mean(axis=0)
    return float(p.max()), str(clf.classes_[int(p.argmax())])


def banc(meta: pd.DataFrame, X: np.ndarray, ind: pd.DataFrame, niveaux=NIVEAUX_BANC) -> pd.DataFrame:
    ind = ind.assign(id_ind=ind["id_ind"].astype(str)).reset_index(drop=True)
    ids = meta["id_ind"].astype(str)
    lignes = []
    for _, r in ind.iterrows():
        i, autres = r["id_ind"], ind[ind["lot"] != r["lot"]]
        for niveau in niveaux:
            taxon = str(r[niveau])
            if taxon == INCONNU:
                continue
            ailleurs = int((autres[niveau].astype(str) == taxon).sum())
            situations = [("nouveau", autres[autres[niveau].astype(str) != taxon], "retiré exprès" if ailleurs else "absent sans son lot")]
            if ailleurs:
                situations.append(("connu", autres, f"{ailleurs} coquillages dans d'autres lots"))
            for situation, ref, comment in situations:
                m = ids.isin(ref["id_ind"]).to_numpy()
                n = (ids == i).to_numpy()
                v = nouveaute(meta[m], X[m], ref, meta[n], X[n]).iloc[0]
                p_max, prefere = _confiance(meta, X, ref, niveau, i)
                lignes.append(dict(id_ind=i, lot=int(r["lot"]), niveau=niveau, taxon=taxon, situation=situation, comment=comment,
                                   n_reference=len(ref), sim_plus_proche=v["sim_plus_proche"], rang_nouveaute=v["rang_nouveaute"],
                                   alerte=bool(v["rang_nouveaute"] <= SEUIL_NOUVEAU), confiance=round(p_max, 3), taxon_prefere=prefere,
                                   plus_proches=v["plus_proches"]))
                print(f"{i:6s} {niveau:7s} {situation:8s} rang {v['rang_nouveaute']:.2f} sim {v['sim_plus_proche']:.2f} "
                      f"confiance {p_max:.2f} {prefere}", flush=True)
    return pd.DataFrame(lignes)


def auroc(nouveaux: np.ndarray, connus: np.ndarray) -> float:
    """Probabilité qu'un cas « nouveau » ait un score plus BAS qu'un cas « connu » (0,5 = hasard, 1 = séparation parfaite)."""
    a, b = np.asarray(nouveaux, float), np.asarray(connus, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return float("nan")
    return float(((a[:, None] < b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def bilan(t: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for niveau, g in t.groupby("niveau", sort=False):
        c, n = g[g["situation"] == "connu"], g[g["situation"] == "nouveau"]
        nat = n[n["comment"] == "absent sans son lot"]
        lignes.append(dict(niveau=niveau, seuil_rang=SEUIL_NOUVEAU, n_connus=len(c), fausses_alertes=int(c["alerte"].sum()),
                           n_nouveaux=len(n), detectes=int(n["alerte"].sum()),
                           n_nouveaux_naturels=len(nat), detectes_naturels=int(nat["alerte"].sum()),
                           auroc_ressemblance=round(auroc(n["sim_plus_proche"], c["sim_plus_proche"]), 3),
                           auroc_rang=round(auroc(n["rang_nouveaute"], c["rang_nouveaute"]), 3),
                           auroc_confiance=round(auroc(n["confiance"], c["confiance"]), 3)))
    return pd.DataFrame(lignes)


def main() -> None:
    from nacre.micro.experiences import charger_spec

    from .pipeline import SPEC

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--sortie", type=Path, default=Path("reports/nouveau_taxon.csv"))
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache, a.spec)
    t = banc(meta.reset_index(drop=True), np.asarray(X), ind)
    t.to_csv(a.sortie, index=False)
    b = bilan(t)
    b.to_csv(a.sortie.with_name(a.sortie.stem + "_bilan.csv"), index=False)
    pd.set_option("display.width", 250)
    print(b.to_string(index=False))
    print(f"BANC_ECRIT {a.sortie}")


if __name__ == "__main__":
    main()
