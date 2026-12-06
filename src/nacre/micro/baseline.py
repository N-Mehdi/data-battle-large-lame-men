"""T06 : baselines micro par grossissement, via le juge commun, consignées dans memory/RESULTS.md.

Une ligne de RESULTS par (variante de features, grossissements, niveau, split).
Features : moyenne des tuiles par image, puis régression logistique ; le juge moyenne les
probabilités des images de chaque coquillage.

Usage (depuis la racine du dépôt) :
    PYTHONPATH=src python -m nacre.micro.baseline --racine <...>/dataset_etudiants --cache ~/work/cache --consigner
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import charger_tableau, table_individus
from nacre.eval import consigner, evaluer

GROSSISSEMENTS = ["200x200", "200x500", "200x1500"]


def charger_features(cache: Path, extracteur: str, variante: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Relit un cache micro et le ramène à une ligne par image (moyenne des tuiles)."""
    df = pd.read_parquet(Path(cache) / "micro" / f"{extracteur}__{variante}.parquet")
    cols = [c for c in df.columns if re.fullmatch(r"f\d+", c)]
    cles = ["id_ind", "piece", "grossissement", "nom_image"]
    df["id_ind"] = df["id_ind"].astype(str)
    df["grossissement"] = df["grossissement"].astype(str)
    moy = df.groupby(cles, sort=False)[cols].mean().reset_index()
    return moy[cles], moy[cols].to_numpy(np.float32)


def zone(nom_image: str) -> str:
    """Clé de zone : nom de l'image sans le suffixe de grossissement (« P2g_3-1a_1_200x500.tif » -> « P2g_3-1a_1 »)."""
    return re.sub(r"_200x\d+\.tiff?$", "", nom_image, flags=re.I)


def selection(meta: pd.DataFrame, X: np.ndarray, mode: str) -> tuple[pd.DataFrame, np.ndarray]:
    """mode : un grossissement (« 200x500 »), « tous » (toutes les images, un seul classifieur),
    ou « concat » (les 3 grossissements d'une même zone concaténés ; zones incomplètes écartées)."""
    if mode == "tous":
        return meta, X
    if mode in GROSSISSEMENTS:
        m = (meta["grossissement"] == mode).to_numpy()
        return meta[m].reset_index(drop=True), X[m]
    if mode == "concat":
        t = meta.assign(zone=meta["nom_image"].map(zone), ligne=np.arange(len(meta)))
        piv = t.pivot_table(index=["id_ind", "piece", "zone"], columns="grossissement", values="ligne", aggfunc="first")
        piv = piv.dropna(subset=GROSSISSEMENTS).astype(int)
        Xc = np.concatenate([X[piv[g].to_numpy()] for g in GROSSISSEMENTS], axis=1)
        return piv.reset_index()[["id_ind", "piece", "zone"]], Xc
    raise ValueError(mode)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--extracteur", default="dinov2reg-b")
    p.add_argument("--variantes", nargs="+",
                   default=["tile224-r1-n16-cls", "tile224-r1-n16-meanpatch", "tile224-r1-n16-mid-meanpatch"])
    p.add_argument("--modes", nargs="+", default=GROSSISSEMENTS + ["tous", "concat"])
    p.add_argument("--niveaux", nargs="+", default=["classe", "ordre"])
    p.add_argument("--splits", nargs="+", default=["ind", "lot"])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--consigner", action="store_true", help="écrire dans memory/RESULTS.md et reports/preds/")
    p.add_argument("--note", default="")
    a = p.parse_args()

    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0]
    for variante in a.variantes:
        meta0, X0 = charger_features(a.cache, a.extracteur, variante)
        for mode in a.modes:
            meta, X = selection(meta0, X0, mode)
            for niveau in a.niveaux:
                for split in a.splits:
                    try:
                        res = evaluer(meta, X, ind, niveau, split, n_jobs=a.jobs)
                    except ValueError as e:
                        print(f"[{variante} {mode} {niveau} {split}] non évaluable : {e}", flush=True)
                        continue
                    rid = ""
                    if a.consigner:
                        note = f"{len(meta)} lignes, moyenne des tuiles par image" + (f" ; {a.note}" if a.note else "")
                        rid = consigner(res, "micro", "micro", f"{a.extracteur} {variante} x{mode}", note=note)
                    print(rid, variante, mode, res.resume(), *res.remarques, flush=True)


if __name__ == "__main__":
    main()
