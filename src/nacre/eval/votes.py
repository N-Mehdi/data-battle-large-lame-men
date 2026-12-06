"""Les votes image par image du modèle de référence (explication, pas un score).

    PYTHONPATH=src python -m nacre.eval.votes --racine <dataset_etudiants> --cache <cache>

Le juge évalue par coquillage : il apprend sur les images des autres lots, donne une probabilité à chaque image du lot tenu à
l'écart, puis fait la moyenne par coquillage. Ici on garde l'étape d'avant la moyenne : pour chaque image, la probabilité donnée
au bon taxon et le taxon qu'elle désigne. Même classifieur, mêmes plis, mêmes coquillages écartés que `juge.evaluer` ; la moyenne
par coquillage est comparée aux prédictions consignées (reports/preds/R54.csv, R56.csv) pour vérifier que c'est bien le même modèle.

Avec `--jury` : le modèle appris sur tous les coquillages étiquetés lit chaque image du jury (aucune étiquette du jury lue),
sortie reports/explo/votes_probas_jury_<niveau>.csv.

Sorties : reports/explo/votes_images.csv, une ligne par image et par niveau ; reports/explo/votes_probas_<niveau>.csv, les mêmes
images avec la probabilité de chaque taxon. Aucun chiffre par image n'est un score du modèle.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REF_PREDS = {"classe": "R54", "ordre": "R56"}


def voter(meta: pd.DataFrame, X: np.ndarray, individus: pd.DataFrame, niveau: str) -> pd.DataFrame:
    """Une ligne par image : probabilité du bon taxon, taxon désigné, pour le modèle appris sans le lot de l'image."""
    from nacre.eval.juge import _ajuster_predire, classifieur_defaut, etiquettes

    lab, _ = etiquettes(individus, niveau)
    garder = meta["id_ind"].astype(str).isin(lab.index).to_numpy()
    m, X = meta[garder].reset_index(drop=True), np.asarray(X)[garder]
    ids = m["id_ind"].astype(str).to_numpy()
    y = lab.reindex(ids).to_numpy()
    lots = individus.set_index("id_ind")["lot"].reindex(ids).to_numpy()
    classes = sorted(lab.unique())
    P = np.zeros((len(X), len(classes)))
    for g in pd.unique(lots):
        te = lots == g
        P[te] = _ajuster_predire(classifieur_defaut, X[~te], y[~te], X[te], classes)
    r = m[["id_ind", "grossissement", "nom_image"]].copy()
    r["lot"], r["niveau"], r["vrai"] = lots, niveau, y
    r["designe"] = np.array(classes)[P.argmax(1)]
    r["p_vrai"] = P[np.arange(len(P)), [classes.index(t) for t in y]].round(4)
    for j, c in enumerate(classes):
        r[f"p_{c}"] = P[:, j].round(4)
    return r


def voter_jury(meta: pd.DataFrame, X: np.ndarray, meta_j: pd.DataFrame, X_j: np.ndarray, individus: pd.DataFrame, niveau: str) -> pd.DataFrame:
    """Une ligne par image du jury : probabilité de chaque taxon, modèle appris sur tous les coquillages étiquetés.
    Aucune étiquette du jury n'est lue."""
    from nacre.eval.juge import _ajuster_predire, classifieur_defaut, etiquettes

    lab, _ = etiquettes(individus, niveau)
    garder = meta["id_ind"].astype(str).isin(lab.index).to_numpy()
    y = lab.reindex(meta["id_ind"].astype(str).to_numpy()[garder]).to_numpy()
    classes = sorted(lab.unique())
    P = _ajuster_predire(classifieur_defaut, np.asarray(X)[garder], y, np.asarray(X_j), classes)
    r = meta_j[["id_ind", "grossissement", "nom_image"]].copy()
    r["lot"] = r["id_ind"].astype(str).str.split("_").str[0].astype(int)
    r["vrai"] = ""
    r["designe"] = np.array(classes)[P.argmax(1)]
    for j, c in enumerate(classes):
        r[f"p_{c}"] = P[:, j].round(4)
    return r


def main() -> None:
    from nacre.data import charger_tableau, table_individus
    from nacre.eval.exploration import REF, _lire, _moyenne

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--jury", action="store_true", help="lit les images du jury avec le modèle appris sur tous les coquillages étiquetés")
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind["id_ind"] = ind["id_ind"].astype(str)
    meta, X = _lire(a.cache, *REF, "etudiants")
    im, M = _moyenne(meta, X, ["id_ind", "grossissement", "nom_image"])  # une ligne par image, comme la référence
    if a.jury:
        mj, Xj = _lire(a.cache / "jury", *REF, "jury")
        imj, Mj = _moyenne(mj, Xj, ["id_ind", "grossissement", "nom_image"])
        for niveau in ("classe", "ordre"):
            v = voter_jury(im, M, imj, Mj, ind, niveau)
            cols = [c for c in v.columns if c.startswith("p_")]
            moy = v.groupby("id_ind", sort=False)[cols].mean()
            for ident, r in moy.iterrows():
                print(f"VOTES_JURY {niveau} {ident} : {r.idxmax()[2:]} {r.max():.3f} ({int((v.id_ind == ident).sum())} images)", flush=True)
            v.to_csv(Path("reports") / "explo" / f"votes_probas_jury_{niveau}.csv", index=False, lineterminator="\n")
        print("VOTES_JURY_OK", flush=True)
        return
    sorties = []
    for niveau in ("classe", "ordre"):
        v = voter(im, M, ind, niveau)
        cols = [c for c in v.columns if c.startswith("p_") and c != "p_vrai"]
        moy = v.groupby("id_ind", sort=False)[cols].mean()
        predit = moy.idxmax(axis=1).str[2:]
        f = Path("reports") / "preds" / f"{REF_PREDS[niveau]}.csv"
        if f.exists():
            ref = pd.read_csv(f, dtype={"id_ind": str}).set_index("id_ind")
            commun = predit.index.intersection(ref.index)
            accord = int((predit[commun] == ref.predit[commun]).sum())
            ecart = float((moy.loc[commun].max(axis=1) - ref.proba_max[commun]).abs().max())
            print(f"VOTES {niveau} : {len(v)} images, {len(predit)} coquillages ; même réponse que {REF_PREDS[niveau]} pour {accord}/{len(commun)} ; écart max de probabilité {ecart:.4f}", flush=True)
        sorties.append(v[["id_ind", "lot", "grossissement", "nom_image", "niveau", "vrai", "designe", "p_vrai"]])
        v.drop(columns=["niveau", "p_vrai"]).to_csv(Path("reports") / "explo" / f"votes_probas_{niveau}.csv", index=False, lineterminator="\n")
    d = pd.concat(sorties, ignore_index=True)
    d.to_csv(Path("reports") / "explo" / "votes_images.csv", index=False, lineterminator="\n")
    print(f"VOTES_OK {len(d)} lignes", flush=True)


if __name__ == "__main__":
    main()
