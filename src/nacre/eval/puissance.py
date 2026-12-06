"""Ce que le juge peut voir : à partir de combien de coquillages un écart apparié avec la référence devient-il « net » ?

    PYTHONPATH=src python -m nacre.eval.puissance        (lit reports/preds/R54.csv et R56.csv, écrit reports/puissance_juge.csv)

Simulation sur les prédictions de la référence, avec le critère des comparaisons (`juge.comparer`, bootstrap apparié,
1 000 tirages, intervalle à 95 % qui exclut 0). On corrige k erreurs de la référence (tous les sous-ensembles), ou on fausse
k coquillages qu'elle lit juste (200 tirages au hasard), et on regarde si l'écart est déclaré net.
Aucun modèle n'est appris, aucun score n'est produit : c'est une mesure de la sensibilité du critère.

    PYTHONPATH=src python -m nacre.eval.puissance agrandir   (écrit reports/puissance_acquisition.csv : le même critère sur un
    jeu 2 à 8 fois plus grand, tiré parmi les coquillages de la référence)
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .juge import comparer

REF = {"classe": "R54", "ordre": "R56"}


def simuler(niveau: str, depot: Path = Path("."), tirages: int = 200, graine: int = 0) -> list[dict]:
    a = pd.read_csv(depot / "reports" / "preds" / f"{REF[niveau]}.csv", dtype={"id_ind": str})
    ev = a[a.evalue]
    faux, justes = list(ev[ev.vrai != ev.predit].id_ind), list(ev[ev.vrai == ev.predit].id_ind)
    taxons = sorted(ev.vrai.unique())
    rng = np.random.default_rng(graine)
    lignes = []

    def resume(k: int, cas: list[dict]) -> dict:
        d = pd.DataFrame(cas)
        return dict(niveau=niveau, n=len(ev), erreurs_reference=len(faux), coquillages_changes=k, cas=len(d),
                    difference=round(d.difference.mean(), 3), ic_bas=round(d.bas.mean(), 3), ic_haut=round(d.haut.mean(), 3),
                    part_nette=round(float(d.net.mean()), 3))

    for k in range(1, len(faux) + 1):  # corrections
        cas = []
        for sub in itertools.combinations(faux, k):
            b = a.copy()
            m = b.id_ind.isin(sub)
            b.loc[m, "predit"] = b.loc[m, "vrai"]
            c = comparer(a, b)
            cas.append(dict(difference=c["difference"], bas=c["ic"][0], haut=c["ic"][1], net=c["ic"][0] > 0))
        lignes.append(resume(k, cas))
    for k in range(1, 7):  # dégradations
        cas = []
        for _ in range(tirages):
            b = a.copy()
            for i in rng.choice(justes, k, replace=False):
                vrai = b.loc[b.id_ind == i, "vrai"].iloc[0]
                b.loc[b.id_ind == i, "predit"] = rng.choice([t for t in taxons if t != vrai])
            c = comparer(a, b)
            cas.append(dict(difference=c["difference"], bas=c["ic"][0], haut=c["ic"][1], net=c["ic"][1] < 0))
        lignes.append(resume(-k, cas))
    return lignes


def agrandir(niveau: str, depot: Path = Path("."), facteurs=(1, 2, 3, 4, 6, 8), parts=(1.0, 0.5), tirages: int = 60, graine: int = 0) -> list[dict]:
    """Et avec plus de coquillages ? On tire, avec remise, un jeu f fois plus grand parmi les coquillages évalués de la référence
    (même taux d'erreur en moyenne), on corrige chaque erreur avec la probabilité `part`, et on applique le même critère.
    Hypothèses fortes, à dire : coquillages indépendants (en réalité ils viennent par lots) et une option qui ne casse rien."""
    a = pd.read_csv(depot / "reports" / "preds" / f"{REF[niveau]}.csv", dtype={"id_ind": str})
    ev = a[a.evalue].reset_index(drop=True)
    rng = np.random.default_rng(graine)
    lignes = []
    for f in facteurs:
        for part in parts:
            cas = []
            for _ in range(tirages):
                t = ev.iloc[rng.integers(0, len(ev), f * len(ev))].copy().reset_index(drop=True)
                t["id_ind"] = [f"s{i}" for i in range(len(t))]
                b = t.copy()
                m = (b.vrai != b.predit).to_numpy() & (rng.random(len(b)) < part)
                b.loc[m, "predit"] = b.loc[m, "vrai"]
                c = comparer(t, b)
                cas.append(dict(net=c["ic"][0] > 0, corriges=int(m.sum()), difference=c["difference"]))
            d = pd.DataFrame(cas)
            lignes.append(dict(niveau=niveau, facteur=f, n=f * len(ev), part_corrigee=part, tirages=tirages, corriges_moyen=round(d.corriges.mean(), 1),
                               difference=round(d.difference.mean(), 3), part_nette=round(float(d.net.mean()), 3)))
            print(lignes[-1], flush=True)
    return lignes


def main(depot: Path = Path(".")) -> pd.DataFrame:
    d = pd.DataFrame(simuler("classe", depot) + simuler("ordre", depot)).sort_values(["niveau", "coquillages_changes"])
    d.to_csv(depot / "reports" / "puissance_juge.csv", index=False, lineterminator="\n")
    return d


if __name__ == "__main__":
    import sys

    if "agrandir" in sys.argv[1:]:
        g = pd.DataFrame(agrandir("classe") + agrandir("ordre"))
        g.to_csv(Path("reports") / "puissance_acquisition.csv", index=False, lineterminator="\n")
        print(g.to_string(index=False))
    else:
        print(main().to_string(index=False))
