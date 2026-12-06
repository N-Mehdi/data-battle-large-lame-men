"""T13 : comparaisons appariées de toutes les options contre une référence, sur les mêmes coquillages.

Pour chaque (niveau, split), chaque ligne de RESULTS est comparée à la ligne de référence :
différence de balanced accuracy (option − référence) et IC95 par bootstrap apparié sur les coquillages.
Un écart n'est « net » que si son intervalle exclut 0. Sortie : reports/comparaisons.csv.

    PYTHONPATH=src python -m nacre.eval.comparaisons
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .figures import lire_results
from .juge import comparer

REFERENCE = ("dinov2reg-b tile224-r1-n16-mid-meanpatch xtous", "logreg C=1")


def main(depot: Path = Path(".")) -> pd.DataFrame:
    res = lire_results(depot)
    res = res[res["split"].isin(["lot", "ind"]) & ~res["note"].str.contains("SONDE|une ligne par coquillage") & (res["modalite"] == "micro")]
    lignes = []
    for (niveau, split), groupe in res.groupby(["niveau", "split"]):
        ref = groupe[(groupe["features"] == REFERENCE[0]) & (groupe["classifieur"] == REFERENCE[1])]
        if ref.empty:
            continue
        ref = ref.iloc[-1]
        pa = pd.read_csv(depot / "reports" / "preds" / f"{ref.id}.csv")
        for r in groupe.itertuples():
            if r.id == ref.id:
                continue
            try:
                c = comparer(pa, pd.read_csv(depot / "reports" / "preds" / f"{r.id}.csv"))
            except (ValueError, FileNotFoundError):
                continue
            lignes.append(dict(niveau=niveau, split=split, reference=ref.id, option=r.id, features=r.features,
                               classifieur=r.classifieur, bal_acc_ref=ref.bal_acc, bal_acc=r.bal_acc,
                               difference=round(c["difference"], 3), ic_bas=round(c["ic"][0], 3), ic_haut=round(c["ic"][1], 3),
                               net=bool(c["ic"][0] > 0 or c["ic"][1] < 0), n_ind=c["n_ind"]))
    df = pd.DataFrame(lignes)
    df.to_csv(depot / "reports" / "comparaisons.csv", index=False)
    return df


if __name__ == "__main__":
    d = main()
    print(f"{len(d)} comparaisons à la référence {REFERENCE}")
    print(d.groupby(["niveau", "split"]).agg(options=("option", "size"), nettes=("net", "sum"),
                                              diff_min=("difference", "min"), diff_max=("difference", "max")).to_string())
    print(d[d["net"]][["niveau", "split", "option", "features", "classifieur", "difference", "ic_bas", "ic_haut"]].to_string(index=False))
