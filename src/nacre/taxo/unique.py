"""Banc « un seul exemple » : un taxon connu par un seul coquillage peut-il quand même être proposé ?

    PYTHONPATH=src python -m nacre.taxo.unique --racine …/dataset_etudiants --cache cache

Le classifieur n'apprend un taxon qu'à partir de 3 coquillages. Les taxons à un seul coquillage (Unionoida, Ostreida,
Pectinida à l'ordre) ne peuvent donc jamais être rendus. Idée mesurée ici : un second canal, par ressemblance. Le taxon
rare est ajouté aux candidats si son unique coquillage de référence est parmi les K plus proches voisins du coquillage.

Simulation, toujours SANS le lot du coquillage dans la référence :
- cas « vrai » : le taxon du coquillage est réduit à un seul coquillage de référence (chacun à son tour) ;
  le retrouve-t-on parmi les K plus proches ? -> rappel ;
- cas « faux » : un autre taxon est réduit à un seul coquillage ; entre-t-il à tort parmi les K plus proches ?
  -> taux de candidats à tort.
Ressemblance : cosinus entre vecteurs moyens par coquillage, centrés-réduits sur la référence (comme `nouveaute`).
Sorties : reports/unique.csv (une ligne par essai) et reports/unique_bilan.csv (taux par niveau, moyennés par
coquillage, intervalle par bootstrap sur les coquillages). Règle de lecture : memory/DECISIONS.md, écrite avant.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import INCONNU, charger_tableau, table_individus

from .hierarchie import _centres

NIVEAUX_BANC = ("ordre", "famille", "genre")
K = 3


def _rang(C: pd.DataFrame, ref_ids: list[str], i: str, r: str) -> tuple[int, float]:
    """Rang de r parmi les voisins de i dans la référence (1 = plus proche), et leur ressemblance."""
    R = C.loc[ref_ids]
    mu, sd = R.mean(axis=0), R.std(axis=0) + 1e-6
    z = lambda d: ((d - mu) / sd).pipe(lambda t: t.div(np.linalg.norm(t, axis=1) + 1e-12, axis=0))
    s = pd.Series(z(R).to_numpy() @ z(C.loc[[i]]).to_numpy()[0], index=ref_ids)
    return int((s > s[r]).sum()) + 1, float(s[r])


def banc(meta: pd.DataFrame, X: np.ndarray, ind: pd.DataFrame, niveaux=NIVEAUX_BANC) -> pd.DataFrame:
    ind = ind.assign(id_ind=ind["id_ind"].astype(str)).reset_index(drop=True)
    C = _centres(meta, X)
    C.index = C.index.astype(str)
    effectif = {n: ind[n].astype(str).value_counts() for n in niveaux}
    lignes = []
    for _, c in ind.iterrows():
        i, autres = c["id_ind"], ind[ind["lot"] != c["lot"]]
        for niveau in niveaux:
            vrai = str(c[niveau])
            if vrai == INCONNU:
                continue
            tax = autres[niveau].astype(str)
            for taxon in sorted(set(tax) - {INCONNU}):
                reste = autres.loc[tax != taxon, "id_ind"].tolist()
                for r in autres.loc[tax == taxon, "id_ind"]:
                    rang, sim = _rang(C, reste + [r], i, r)
                    lignes.append(dict(id_ind=i, lot=int(c["lot"]), niveau=niveau, taxon_vrai=vrai, cas="vrai" if taxon == vrai else "faux",
                                       taxon_ref=taxon, ref_unique=r, isole_reel=bool(effectif[niveau][taxon] == 1),
                                       n_reference=len(reste) + 1, rang=rang, sim=round(sim, 3)))
        print(f"{i:6s} fait", flush=True)
    return pd.DataFrame(lignes)


def _taux(g: pd.DataFrame, k: int, n_boot: int = 2000, graine: int = 0) -> tuple[float, float, float, int]:
    """Taux « r parmi les k plus proches », moyenné par coquillage ; intervalle à 95 % par bootstrap sur les coquillages."""
    par = (g["rang"] <= k).groupby(g["id_ind"]).mean().to_numpy()
    if not len(par):
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(graine)
    b = par[rng.integers(0, len(par), (n_boot, len(par)))].mean(axis=1)
    return float(par.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(par)


def bilan(t: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for niveau, g in t.groupby("niveau", sort=False):
        for cas, sous in (("vrai", g[g["cas"] == "vrai"]), ("faux", g[g["cas"] == "faux"]),
                          ("faux, isolé réel", g[(g["cas"] == "faux") & g["isole_reel"]])):
            ligne = dict(niveau=niveau, cas=cas, n_essais=len(sous), n_reference_moyen=round(float(sous["n_reference"].mean()), 1) if len(sous) else np.nan)
            for k in (1, K):
                m, bas, haut, n = _taux(sous, k)
                ligne.update({f"taux_k{k}": round(m, 3), f"ic_bas_k{k}": round(bas, 3), f"ic_haut_k{k}": round(haut, 3)})
                ligne["n_coquillages"] = n
            # hasard : k coquillages tirés au sort dans la référence
            ligne["hasard_k1"] = round(float((1 / sous["n_reference"]).mean()), 3) if len(sous) else np.nan
            ligne[f"hasard_k{K}"] = round(float((K / sous["n_reference"]).clip(upper=1).mean()), 3) if len(sous) else np.nan
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def main() -> None:
    from nacre.micro.experiences import charger_spec

    from .pipeline import SPEC

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--sortie", type=Path, default=Path("reports/unique.csv"))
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
    # Par taxon, à l'ordre : où le canal marche et où il échoue
    o = t[(t["niveau"] == "ordre") & (t["cas"] == "vrai")]
    print(o.assign(dans_k=o["rang"] <= K).groupby("taxon_vrai").agg(essais=("rang", "size"), rappel_k=("dans_k", "mean"), rang_median=("rang", "median")).round(2).to_string())
    print(f"BANC_ECRIT {a.sortie}")


if __name__ == "__main__":
    main()
