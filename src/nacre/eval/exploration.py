"""Exploration des données : ce que contiennent les images avant tout modèle supervisé.

Deux temps, parce que les images et les caches ne sont que sur Onyxia :
    PYTHONPATH=src python -m nacre.eval.exploration donnees --racine <...>/dataset_etudiants --jury <...>/dataset_jury --cache ~/work/cache
        écrit reports/explo/*.csv (petits tableaux agrégés) et reports/explo/tuiles/*.jpg (une tuile typique par coquillage et grossissement)
    PYTHONPATH=src python -m nacre.eval.figures_explo
        dessine reports/figures/explo_*.png à partir de ces tableaux (peut tourner sans les images)
Aucun score n'est produit ici : rien ne va dans RESULTS.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

REF = ("dinov2reg-b", "tile224-r1-n16-mid-meanpatch")
STATS = ("texture", "tile224-r1-n16-stats")
FFT = ("texture", "tile224-r1-n16-fft")
GROSSISSEMENTS = ["200x200", "200x500", "200x1500"]
UM_PAR_PX = {"200x200": 0.74, "200x500": 0.29, "200x1500": 0.10}  # estimé sur les barres d'échelle, à 5 % près
NIVEAUX = ["classe", "ordre", "famille", "genre", "espece"]
N_BANDES = 20


def _lire(cache: Path, extracteur: str, variante: str, jeu: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(Path(cache) / "micro" / f"{extracteur}__{variante}.parquet")
    cols = [c for c in df.columns if re.fullmatch(r"f\d+", c)]
    meta = df[["id_ind", "grossissement", "nom_image", "tuile"]].copy()
    meta["id_ind"] = meta["id_ind"].astype(str)
    meta["grossissement"] = meta["grossissement"].astype(str)
    meta["jeu"] = jeu
    return meta, df[cols].to_numpy(np.float32)


def _deux_jeux(a, extracteur, variante):
    m1, x1 = _lire(a.cache, extracteur, variante, "etudiants")
    m2, x2 = _lire(a.cache / "jury", extracteur, variante, "jury")
    return pd.concat([m1, m2], ignore_index=True), np.concatenate([x1, x2])


def _moyenne(meta: pd.DataFrame, X: np.ndarray, cles: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    g = pd.DataFrame(X).groupby([meta[c].to_numpy() for c in cles], sort=False).mean()
    idx = g.index.to_frame(index=False)
    idx.columns = cles
    return idx, g.to_numpy(np.float64)


def donnees(a) -> None:
    from nacre.data import charger_tableau, table_individus
    from nacre.micro.tuiles import lire_image, positions_grille

    sortie = Path("reports") / "explo"
    (sortie / "tuiles").mkdir(parents=True, exist_ok=True)
    tab = {"etudiants": charger_tableau(a.racine), "jury": charger_tableau(a.jury)}
    racine = {"etudiants": a.racine, "jury": a.jury}
    ind = pd.concat([table_individus(t).assign(jeu=j) for j, t in tab.items()], ignore_index=True)
    ind["id_ind"] = ind["id_ind"].astype(str)
    ind = ind[ind["n_micro"] > 0]

    # 1. Coquillages : ACP des descriptions moyennes (axes appris sur le jeu étiqueté seulement), similarité cosinus.
    meta, X = _deux_jeux(a, *REF)
    cq, M = _moyenne(meta, X, ["jeu", "id_ind"])
    etu = (cq["jeu"] == "etudiants").to_numpy()
    mu, sd = M[etu].mean(axis=0), M[etu].std(axis=0) + 1e-9
    Z = (M - mu) / sd
    _, s, vt = np.linalg.svd(Z[etu], full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    P = Z @ vt[:3].T
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    sim = pd.DataFrame(Zn @ Zn.T, index=cq["jeu"] + ":" + cq["id_ind"], columns=cq["jeu"] + ":" + cq["id_ind"])
    sim.round(4).to_csv(sortie / "similarite.csv")
    cq = cq.assign(pc1=P[:, 0], pc2=P[:, 1], pc3=P[:, 2], var1=var[0], var2=var[1], var3=var[2])
    cq = cq.merge(ind[["jeu", "id_ind", "lot", "n_micro"] + [n for n in NIVEAUX if n in ind.columns]], on=["jeu", "id_ind"], how="left")

    # 2. Images : mêmes axes d'ACP mais au niveau image (dispersion à l'intérieur d'un coquillage), statistiques techniques.
    im, Mi = _moyenne(meta, X, ["jeu", "id_ind", "grossissement", "nom_image"])
    mi, si = Mi[(im["jeu"] == "etudiants").to_numpy()].mean(axis=0), Mi[(im["jeu"] == "etudiants").to_numpy()].std(axis=0) + 1e-9
    Zi = (Mi - mi) / si
    _, s2, vt2 = np.linalg.svd(Zi[(im["jeu"] == "etudiants").to_numpy()], full_matrices=False)
    Pi = Zi @ vt2[:2].T
    im = im.assign(pc1=Pi[:, 0], pc2=Pi[:, 1], var1=(s2 ** 2 / (s2 ** 2).sum())[0], var2=(s2 ** 2 / (s2 ** 2).sum())[1])
    ms, S = _deux_jeux(a, *STATS)
    st, Sm = _moyenne(ms, S, ["jeu", "id_ind", "grossissement", "nom_image"])
    st = st.assign(luminosite=Sm[:, 0], contraste=Sm[:, 1], rouge=Sm[:, 4], vert=Sm[:, 5], bleu=Sm[:, 6], nettete=Sm[:, 10])
    im = im.merge(st, on=["jeu", "id_ind", "grossissement", "nom_image"], how="left")
    im.round(4).to_csv(sortie / "images.csv", index=False)
    tech = im.groupby(["jeu", "id_ind"])[["luminosite", "contraste", "rouge", "vert", "bleu", "nettete"]].mean().reset_index()
    cq.merge(tech, on=["jeu", "id_ind"], how="left").round(4).to_csv(sortie / "coquillages.csv", index=False)

    # 3. Spectres de Fourier : part de la puissance par bande de fréquence, par coquillage et grossissement.
    mf, F = _deux_jeux(a, *FFT)
    sp, Fm = _moyenne(mf, F, ["jeu", "id_ind", "grossissement"])
    bornes = np.geomspace(2.0 / 224, 0.5, N_BANDES + 1)
    lignes = []
    for i, r in sp.iterrows():
        for b in range(N_BANDES):
            f = float(np.sqrt(bornes[b] * bornes[b + 1]))
            lignes.append({**r.to_dict(), "bande": b, "frequence_cycles_px": f,
                           "periode_um": UM_PAR_PX[r["grossissement"]] / f, "part_puissance": Fm[i, b]})
        lignes[-1]["anisotropie"] = Fm[i, 21]
    pd.DataFrame(lignes).round(5).to_csv(sortie / "spectres.csv", index=False)

    # 4. Une tuile typique par coquillage et grossissement : la plus proche de la description moyenne du coquillage.
    n_ecrites = 0
    for (jeu, id_ind, g), idx in meta.groupby(["jeu", "id_ind", "grossissement"]).indices.items():
        Xg = X[idx] - mu
        centre = Xg.mean(axis=0)
        cos = (Xg @ centre) / (np.linalg.norm(Xg, axis=1) * np.linalg.norm(centre) + 1e-9)
        r = meta.iloc[idx[int(np.argmax(cos))]]
        t = tab[jeu]
        chemin = Path(racine[jeu]) / t.loc[t["nom_image"] == r["nom_image"], "chemin"].iloc[0]
        try:
            img = lire_image(chemin)
        except Exception as e:
            print("illisible :", chemin, e, flush=True)
            continue
        y, x = positions_grille(img.shape[0], img.shape[1], 224)[int(r["tuile"])]
        from PIL import Image

        Image.fromarray(img[y : y + 224, x : x + 224]).save(sortie / "tuiles" / f"{jeu}_{id_ind}_{g}.jpg", quality=88)
        n_ecrites += 1
    print(f"EXPLO_DONNEES_OK {len(cq)} coquillages, {len(im)} images, {n_ecrites} tuiles typiques", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["donnees"])
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--jury", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    donnees(p.parse_args())


if __name__ == "__main__":
    main()
