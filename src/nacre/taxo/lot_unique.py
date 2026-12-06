"""Banc « lot unique » : que vaut un taxon appris sur les coquillages d'un seul lot ?

    PYTHONPATH=src python -m nacre.taxo.lot_unique --racine …/dataset_etudiants --cache cache

Cas réel : les 5 Veneroida sont tous dans le lot 11. Le modèle livré apprend cet ordre, mais le juge par lot ne peut
pas le vérifier (lot 11 dehors, il ne reste aucun Veneroida pour l'apprendre). On simule donc la même situation sur les
taxons présents dans plusieurs lots : le taxon T n'est gardé à l'entraînement que dans UN lot source S ; on teste sur
un autre lot H, entièrement dehors.
- rappel : les coquillages de T du lot H sont-ils lus T ? (référence : même pli, T appris sur tous ses autres lots)
- fausses lectures : les coquillages d'autres taxons du lot H sont-ils lus T à tort ?
Même classifieur et même unité (coquillage) que le juge. Sorties : reports/lot_unique.csv (une ligne par essai et
coquillage) et reports/lot_unique_bilan.csv. Règle de lecture : memory/DECISIONS.md, écrite avant.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import charger_tableau, table_individus
from nacre.eval.juge import _ajuster_predire, classifieur_defaut, etiquettes

NIVEAUX_BANC = ("ordre", "famille", "genre")


def banc(meta: pd.DataFrame, X: np.ndarray, ind: pd.DataFrame, niveaux=NIVEAUX_BANC, n_jobs: int = 1) -> pd.DataFrame:
    from joblib import Parallel, delayed

    ind = ind.assign(id_ind=ind["id_ind"].astype(str))
    lot_de = ind.set_index("id_ind")["lot"]
    taches = []
    for niveau in niveaux:
        lab, _ = etiquettes(ind, niveau)
        classes = sorted(lab.unique())
        if len(classes) < 2:
            continue
        garder = meta["id_ind"].astype(str).isin(lab.index).to_numpy()
        ids = meta["id_ind"].astype(str).to_numpy()[garder]
        Xn, y, lots = X[garder], lab.reindex(ids).to_numpy(), lot_de.reindex(ids).to_numpy()
        for T in classes:
            lots_T = sorted(pd.unique(lots[y == T]))
            if len(lots_T) < 2:
                continue  # taxon d'un seul lot : c'est le cas qu'on ne peut pas simuler
            for H in lots_T:
                te = np.flatnonzero(lots == H)
                ref = np.flatnonzero(lots != H)
                taches.append((niveau, T, None, H, classes, ids, y, Xn, ref, te))
                for S in lots_T:
                    if S != H:
                        tr = np.flatnonzero((lots != H) & ((y != T) | (lots == S)))
                        taches.append((niveau, T, S, H, classes, ids, y, Xn, tr, te))

    def un(niveau, T, S, H, classes, ids, y, Xn, tr, te):
        P = _ajuster_predire(classifieur_defaut, Xn[tr], y[tr], Xn[te], classes)
        u = pd.DataFrame(P, columns=classes).groupby(ids[te], sort=False).mean()
        vrai = pd.Series(y[te], index=ids[te]).groupby(level=0, sort=False).first()
        return [dict(niveau=niveau, taxon=T, lot_source=-1 if S is None else int(S), lot_test=int(H),
                     n_source=int(len(set(ids[tr][y[tr] == T]))), id_ind=i, vrai=vrai[i], predit=u.loc[i].idxmax(),
                     p_taxon=round(float(u.loc[i, T]), 4)) for i in u.index]

    return pd.DataFrame([l for bloc in Parallel(n_jobs=n_jobs)(delayed(un)(*t) for t in taches) for l in bloc])


def _taux(v: pd.Series, n_boot: int = 2000, graine: int = 0) -> tuple[float, float, float, int]:
    """Taux moyenné par coquillage, intervalle à 95 % par bootstrap sur les coquillages."""
    par = v.to_numpy(dtype=float)
    if not len(par):
        return float("nan"), float("nan"), float("nan"), 0
    b = par[np.random.default_rng(graine).integers(0, len(par), (n_boot, len(par)))].mean(axis=1)
    return float(par.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(par)


def bilan(t: pd.DataFrame) -> pd.DataFrame:
    t = t.assign(lu_T=t["predit"] == t["taxon"], est_T=t["vrai"] == t["taxon"])
    seul, ref = t[t["lot_source"] >= 0], t[t["lot_source"] < 0]
    lignes = []
    coupes = [("tous", seul, ref)] + [(f"source de {k} coquillages ou plus", seul[seul["n_source"] >= k], ref) for k in (2, 3)]
    for niveau in t["niveau"].unique():
        for nom, s, r in coupes:
            s, r = s[s["niveau"] == niveau], r[r["niveau"] == niveau]
            paires = s[["taxon", "lot_test"]].drop_duplicates()
            r = r.merge(paires, on=["taxon", "lot_test"])  # référence sur les mêmes lots de test
            ligne = dict(niveau=niveau, coupe=nom, n_essais=int(s[["taxon", "lot_source", "lot_test"]].drop_duplicates().shape[0]))
            for cle, d, col in (("rappel_lot_unique", s[s["est_T"]], "lu_T"), ("rappel_reference", r[r["est_T"]], "lu_T"),
                                ("faux_lot_unique", s[~s["est_T"]], "lu_T"), ("faux_reference", r[~r["est_T"]], "lu_T")):
                m, bas, haut, n = _taux(d.groupby("id_ind")[col].mean())
                ligne.update({cle: round(m, 3), cle + "_bas": round(bas, 3), cle + "_haut": round(haut, 3), cle + "_n": n})
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def main() -> None:
    from nacre.micro.experiences import charger_spec

    from .pipeline import SPEC

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--sortie", type=Path, default=Path("reports/lot_unique.csv"))
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache, a.spec)
    t = banc(meta.reset_index(drop=True), np.asarray(X), ind, n_jobs=a.jobs)
    t.to_csv(a.sortie, index=False)
    b = bilan(t)
    b.to_csv(a.sortie.with_name(a.sortie.stem + "_bilan.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(b.to_string(index=False))
    s = t[(t["lot_source"] >= 0) & (t["vrai"] == t["taxon"])]
    print(s.assign(lu=s["predit"] == s["taxon"]).groupby(["niveau", "taxon", "lot_source", "n_source"])
          .agg(coquillages=("id_ind", "nunique"), rappel=("lu", "mean"), p_moyenne=("p_taxon", "mean")).round(2).to_string())
    print(f"BANC_ECRIT {a.sortie}")


if __name__ == "__main__":
    main()
