"""Balayage des niveaux de garantie des ensembles conformes, de 95 % à 50 % par pas de 5 %.

    PYTHONPATH=src python -m nacre.eval.paliers --preds classe=R54 ordre=R56 famille=R75 genre=R77

Question : quel palier tranche le plus de coquillages en gardant une bonne précision ? Rien n'est réentraîné : on relit
les prédictions hors-pli du juge (reports/preds/R##.csv), ensembles calibrés hors lot, unité coquillage, comme le pipeline.
Sorties : reports/paliers.csv (une ligne par niveau et palier) et reports/paliers_chaine.csv (réponse de bout en bout,
classe puis ordre, par palier). Règle de choix : memory/DECISIONS.md, écrite avant.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .conforme import hors_lot

PALIERS = tuple(round(0.05 * k, 2) for k in range(1, 11))  # alpha de 0,05 à 0,50


def par_niveau(preds: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    lignes, ensembles = [], {}
    for niveau, d in preds.items():
        for alpha in PALIERS:
            h = hors_lot(d, alpha, "coquillage")
            ensembles[(niveau, alpha)] = h
            e = h[h["evalue"]]
            seul = e["taille"] == 1
            justes = int((seul & e["couvert"]).sum())
            lignes.append(dict(niveau=niveau, garantie=round(1 - alpha, 2), n=len(e), seuil_proba=round(float(e["seuil_proba"].median()), 3),
                               tranches=int(seul.sum()), justes=justes, faux=int(seul.sum()) - justes,
                               hesitations=int((e["taille"] > 1).sum()), vides=int((e["taille"] == 0).sum()),
                               precision_tranches=round(justes / seul.sum(), 3) if seul.sum() else float("nan"),
                               couverture=round(float(e["couvert"].mean()), 3)))
    return pd.DataFrame(lignes), ensembles


def chaine(ensembles: dict) -> pd.DataFrame:
    """De bout en bout sur les coquillages évalués à l'ordre : on ne lit l'ordre que si la classe est tranchée."""
    lignes = []
    for alpha in PALIERS:
        c = ensembles[("classe", alpha)].set_index("id_ind")
        o = ensembles[("ordre", alpha)]
        o = o[o["evalue"]].set_index("id_ind")
        cl = c.reindex(o.index)
        classe_ok, classe_tr = cl["couvert"] & (cl["taille"] == 1), cl["taille"] == 1
        ordre_tr, ordre_ok = classe_tr & (o["taille"] == 1), classe_ok & (o["taille"] == 1) & o["couvert"]
        faux = (classe_tr & ~classe_ok) | (classe_ok & (o["taille"] == 1) & ~o["couvert"])
        lignes.append(dict(garantie=round(1 - alpha, 2), n=len(o), ordre_juste=int(ordre_ok.sum()), reponse_fausse=int(faux.sum()),
                           arret_classe_juste=int((classe_ok & (o["taille"] != 1)).sum()), sans_reponse=int((~classe_tr).sum()),
                           faux_lesquels=" ; ".join(faux[faux].index)))
    return pd.DataFrame(lignes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds", nargs="+", required=True, help="niveau=R## ...")
    p.add_argument("--dossier", type=Path, default=Path("reports/preds"))
    p.add_argument("--sortie", type=Path, default=Path("reports/paliers.csv"))
    a = p.parse_args()
    preds = {n: pd.read_csv(a.dossier / f"{r}.csv", dtype={"id_ind": str}) for n, r in (x.split("=") for x in a.preds)}
    t, ens = par_niveau(preds)
    t.to_csv(a.sortie, index=False)
    c = chaine(ens)
    c.to_csv(a.sortie.with_name(a.sortie.stem + "_chaine.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
