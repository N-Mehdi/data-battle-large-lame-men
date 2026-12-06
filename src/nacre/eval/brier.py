"""Second regard sur les options, plus sensible que l'exactitude : le score de Brier par coquillage, apparié à la référence.

    PYTHONPATH=src python -m nacre.eval.brier        (lit memory/RESULTS.md et reports/preds, écrit reports/comparaisons_brier.csv)

Pour chaque ligne de RESULTS évaluée par lot sur les images d'origine (mêmes filtres que le collier des essais), on relit
les probabilités enregistrées par le juge. Score de Brier d'un coquillage : somme, sur les taxons, du carré de l'écart entre la
probabilité donnée et la bonne réponse (0 = parfait, 2 = tout faux avec certitude). Moyenne par taxon puis entre taxons, comme
l'exactitude équilibrée. Écart option − référence et intervalle à 95 % par bootstrap apparié sur les coquillages.
Un écart négatif est en faveur de l'option. Rien n'est appris, rien n'est consigné dans RESULTS : c'est une relecture.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .figures_nuit import ID_REF, famille, resultats


def brier(p: pd.DataFrame) -> pd.Series | None:
    """Score de Brier par coquillage évalué ; None si les probabilités manquent."""
    p = p[p.evalue.astype(bool)].set_index("id_ind")
    cols = [c for c in p.columns if c.startswith("p_")]
    if not cols or p[cols].isna().any().any():
        return None
    P = p[cols].to_numpy(float)
    Y = np.stack([(p.vrai == c[2:]).to_numpy(float) for c in cols], axis=1)
    if (Y.sum(1) != 1).any():  # un vrai taxon absent des colonnes : pas comparable
        return None
    return pd.Series(((P - Y) ** 2).sum(1), index=p.index)


def equilibre(b: np.ndarray, vrai: np.ndarray, poids: np.ndarray) -> np.ndarray:
    """Moyenne par taxon puis entre taxons, pour chaque ligne de poids (tirages bootstrap)."""
    m = []
    for t in np.unique(vrai):
        k = vrai == t
        with np.errstate(invalid="ignore", divide="ignore"):
            m.append((poids[:, k] * b[k]).sum(1) / poids[:, k].sum(1))
    return np.nanmean(np.stack(m), axis=0)


def main(depot: Path = Path("."), n_boot: int = 1000, graine: int = 0) -> pd.DataFrame:
    r = resultats()
    r = r[(r.split == "lot") & r.niveau.isin(ID_REF) & ~r.classifieur.str.contains("perturb")]
    lire = lambda i: pd.read_csv(depot / "reports" / "preds" / f"{i}.csv", dtype={"id_ind": str})
    lignes = []
    for niveau, ref in ID_REF.items():
        pa = lire(ref)
        a = brier(pa)
        vrai = pa[pa.evalue.astype(bool)].set_index("id_ind").vrai.reindex(a.index).to_numpy()
        rng = np.random.default_rng(graine)
        tirages = rng.integers(0, len(a), (n_boot, len(a)))
        poids = np.stack([np.bincount(t, minlength=len(a)) for t in tirages]).astype(float)
        un = np.ones((1, len(a)))
        for x in r[r.niveau == niveau].itertuples():
            f = depot / "reports" / "preds" / f"{x.id}.csv"
            if x.id == ref or not f.exists():
                continue
            pb = lire(x.id)
            b = brier(pb)
            base = dict(niveau=niveau, option=x.id, features=x.features, classifieur=x.classifieur, famille=famille(x.features, x.classifieur), bal_acc=x.bal)
            if b is None or set(b.index) != set(a.index):
                lignes.append(base | dict(brier=np.nan))
                continue
            b = b.reindex(a.index)
            franc = bool(((pb[[c for c in pb.columns if c.startswith("p_")]].to_numpy(float) % 1) == 0).all())  # probabilités tout ou rien
            d = equilibre(b.to_numpy(), vrai, poids) - equilibre(a.to_numpy(), vrai, poids)
            d0 = float(equilibre(b.to_numpy(), vrai, un)[0] - equilibre(a.to_numpy(), vrai, un)[0])
            bas, haut = np.nanpercentile(d, [2.5, 97.5])
            lignes.append(base | dict(brier=round(float(equilibre(b.to_numpy(), vrai, un)[0]), 4), brier_ref=round(float(equilibre(a.to_numpy(), vrai, un)[0]), 4),
                                      difference=round(d0, 4), ic_bas=round(float(bas), 4), ic_haut=round(float(haut), 4),
                                      net=bool(bas > 0 or haut < 0), tout_ou_rien=franc))
    d = pd.DataFrame(lignes)
    d.to_csv(depot / "reports" / "comparaisons_brier.csv", index=False, lineterminator="\n")
    return d


if __name__ == "__main__":
    d = main()
    v = d.dropna(subset=["brier"])
    v = v[~v.tout_ou_rien.astype(bool)]
    print(f"{len(d)} lignes, {len(v)} avec probabilités graduées")
    for niveau, g in v.groupby("niveau"):
        mieux, pire = g[g.net & (g.difference < 0)], g[g.net & (g.difference > 0)]
        print(f"{niveau} : {len(g)} essais, Brier de la référence {g.brier_ref.iloc[0]}, nets en faveur {len(mieux)} ({len(mieux) / len(g):.0%}), nets en défaveur {len(pire)} ({len(pire) / len(g):.0%})")
        print(g.assign(sens=np.where(~g.net, "non net", np.where(g.difference < 0, "mieux", "pire"))).pivot_table(index="famille", columns="sens", values="option", aggfunc="count", fill_value=0).to_string())
        print(mieux.sort_values("difference")[["option", "features", "classifieur", "bal_acc", "brier", "difference", "ic_bas", "ic_haut"]].head(25).to_string(index=False))
