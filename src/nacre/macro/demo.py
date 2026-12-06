"""Matière pour la démo et la fusion : une vignette par angle d'éclairage et par coquillage, et la
ressemblance entre coquillages vue par un réseau gelé (deuxième avis, indépendant de l'indice d'iridescence).

Lit les radiances fusionnées déjà en cache (`<cache>/macro/hdr8/<sous_dossier>.npz`), n'ouvre aucun TIFF.
Sorties : reports/demo/macro/<id>_<angle>.jpg, reports/demo/macro/index.json, reports/macro_similarite.csv.

    PYTHONPATH=src python -m nacre.macro.demo --cache ~/work/cache ~/work/cache/jury
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.macro import couleur_angle as ca


def main() -> None:
    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, nargs="+", required=True)
    p.add_argument("--facteur", type=int, default=8)
    p.add_argument("--sortie", type=Path, default=Path("reports/demo/macro"))
    p.add_argument("--similarite", type=Path, default=Path("reports/macro_similarite.csv"))
    p.add_argument("--extracteur", default="dinov2reg-b")
    a = p.parse_args()

    pieces = {}
    for cache in a.cache:
        for f in sorted((cache / "macro" / f"hdr{a.facteur}").glob("*.npz")):
            d = np.load(f)
            lot, ind = re.fullmatch(r"lot(\d+)_ind(\d+)", f.stem).groups()
            pieces[f"{lot}_{ind}"] = (d["radiance"], d["masque"], [float(x) for x in d["angles"]])
    hauts = [np.percentile(R[:, m].max(axis=-1), 99.5) for R, m, _ in pieces.values()]
    echelle = float(1.0 / np.median(hauts))  # même gain pour tous : les pièces restent comparables

    a.sortie.mkdir(parents=True, exist_ok=True)
    index, vignettes = {}, {}
    for ident, (R, masque, angles) in pieces.items():
        boite = ca._boite(masque)
        fichiers = []
        for k, ang in enumerate(angles):
            v = ca._vignette(R[k], masque, boite, echelle)
            nom = f"{ident}_{int(ang):02d}.jpg"
            Image.fromarray(v).save(a.sortie / nom, quality=90)
            fichiers.append(nom)
            vignettes[(ident, int(ang))] = v
        index[ident] = {"angles": [int(x) for x in angles], "fichiers": fichiers, "largeur": int(v.shape[1]), "hauteur": int(v.shape[0])}
        print("vignettes", ident, v.shape, flush=True)
    (a.sortie / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")

    # Deuxième avis : description de chaque vignette par le réseau gelé, cosinus à angle égal, moyenne sur les angles.
    from nacre.micro.features import creer_extracteur

    ext = creer_extracteur(a.extracteur)
    cles = sorted(vignettes)
    F = {}
    for c in cles:
        img = np.asarray(Image.fromarray(vignettes[c]).resize((448, 448), Image.BICUBIC))
        F[c] = ext([img])
    lignes = []
    for variante in ("cls", "meanpatch"):
        M = np.stack([F[c][variante][0] for c in cles])
        M = M - M.mean(axis=0)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        pos = {c: i for i, c in enumerate(cles)}
        ids = sorted(pieces)
        for x in ids:
            for y in ids:
                if x == y:
                    continue
                communs = [g for g in index[x]["angles"] if g in index[y]["angles"]]
                s = float(np.mean([M[pos[(x, g)]] @ M[pos[(y, g)]] for g in communs]))
                lignes.append(dict(a=x, b=y, variante=variante, similarite=round(s, 4), n_angles=len(communs)))
    sim = pd.DataFrame(lignes)
    a.similarite.parent.mkdir(parents=True, exist_ok=True)
    sim.to_csv(a.similarite, index=False)
    for variante, g in sim.groupby("variante"):
        print(variante)
        print(g.pivot(index="a", columns="b", values="similarite").round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
