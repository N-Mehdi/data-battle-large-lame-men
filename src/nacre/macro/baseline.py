"""T07 : baseline macro par angle, passée par le juge commun (question 3).

Le jeu macro étiqueté compte 5 coquillages, tous du lot 20, de 5 taxons différents. Seule la classe a deux
catégories d'au moins 2 coquillages (2 bivalves, 3 gastéropodes) : on l'évalue en laissant un coquillage dehors,
avec `min_ind=2` au lieu de 3. C'est un contrôle, pas un résultat : avec 5 coquillages l'intervalle couvre presque
tout, et c'est ce que ces lignes montrent. Le seul découpage possible est `ind` (un seul lot).

Descripteurs : ceux de `reports/macro_couleur_angle.csv` (clarté, chroma, a*, b*, parts colorée et spéculaire).
Options : un angle seul (10 lignes), les 10 angles vus un par un (« tous »), concaténés, et l'indice d'iridescence seul.

    PYTHONPATH=src python -m nacre.macro.baseline --racine <...>/dataset_etudiants --consigner
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nacre.data import charger_tableau, table_individus
from nacre.eval import consigner, evaluer
from nacre.eval.classifieurs import CLASSIFIEURS

DESCRIPTEURS = ["log_radiance", "L_moy", "L_p95", "chroma_moy", "chroma_p95", "a_moy", "b_moy", "part_coloree", "part_speculaire"]
NOTE = "T07, contrôle : 5 coquillages du lot 20 (2 bivalves, 3 gastéropodes), min 2 par classe au lieu de 3 ; non concluant par construction"


def options(macro: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """{nom de l'option: (meta, X)} à partir du tableau coquillage x angle."""
    macro = macro.assign(id_ind=macro["id_ind"].astype(str))
    sorties = {}
    for angle, g in macro.groupby("angle_illumination"):
        sorties[f"couleur-angle x{angle:.0f}°"] = (g[["id_ind"]].reset_index(drop=True), g[DESCRIPTEURS].reset_index(drop=True))
    sorties["couleur-angle xtous-les-angles"] = (macro[["id_ind"]].reset_index(drop=True), macro[DESCRIPTEURS].reset_index(drop=True))
    large = macro.pivot_table(index="id_ind", columns="angle_illumination", values=DESCRIPTEURS)
    large = large.dropna(axis=1).reset_index()
    sorties["couleur-angle xangles-concaténés"] = (large[["id_ind"]].droplevel(1, axis=1), large.drop(columns="id_ind", level=0))
    irid = macro.groupby("id_ind", as_index=False)["iridescence"].first()
    sorties["indice d'iridescence seul"] = (irid[["id_ind"]], irid[["iridescence"]])
    return sorties


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--macro", type=Path, default=Path("reports/macro_couleur_angle.csv"))
    p.add_argument("--consigner", action="store_true")
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_macro"] > 0].copy()
    macro = pd.read_csv(a.macro, dtype={"id_ind": str})
    macro = macro[(macro["jeu"] == a.racine.name) & macro["id_ind"].isin(ind["id_ind"].astype(str))]
    for nom, (meta, X) in options(macro).items():
        try:
            res = evaluer(meta, X.to_numpy(float), ind, "classe", "ind", classifieur=CLASSIFIEURS["logreg C=1"], min_ind=2)
        except ValueError as e:
            print(f"[{nom}] non évaluable : {e}", flush=True)
            continue
        rid = consigner(res, "macro", "macro", nom, classifieur="logreg C=1", note=NOTE) if a.consigner else ""
        print(rid, nom, res.resume(), *res.remarques, flush=True)


if __name__ == "__main__":
    main()
