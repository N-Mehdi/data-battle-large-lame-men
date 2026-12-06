"""À coquillage égal, quelles images votent le mieux ?

Croise les votes image par image (`reports/explo/votes_images.csv`, `python -m nacre.eval.votes`) avec les statistiques
d'image de l'exploration (`reports/explo/images.csv` : luminosité, contraste, netteté, couleur). Tout est centré sur la
moyenne du coquillage et du grossissement : on compare les images d'un même coquillage entre elles, jamais deux coquillages.
Explication et consigne d'acquisition ; aucun chiffre ici n'est un score du modèle.

    python -m nacre.eval.quelles_images     # écrit reports/explo/quelles_images.csv et quelles_images_grossissements.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .votes import REF_PREDS

STATS = ("nettete", "luminosite", "contraste", "rouge", "bleu")
NL = chr(10)


def liens(v: pd.DataFrame, stats=STATS) -> pd.DataFrame:
    """Une ligne par (coquillage, statistique) : corrélation de rang entre la probabilité du bon taxon et la statistique,
    images centrées sur la moyenne de leur coquillage et de leur grossissement."""
    lignes = []
    for ident, g in v.groupby("id_ind", sort=False):
        c = g.groupby("grossissement")[["p_vrai", *stats]].transform(lambda x: x - x.mean())
        for s in stats:
            if c.p_vrai.std() < 1e-9 or c[s].std() < 1e-9:
                continue
            lignes.append(dict(id_ind=ident, stat=s, images=len(g), rho=round(float(spearmanr(c.p_vrai, c[s])[0]), 4)))
    return pd.DataFrame(lignes)


def resume(l: pd.DataFrame, n_boot: int = 2000, graine: int = 0) -> pd.DataFrame:
    """Médiane des corrélations par statistique, intervalle par bootstrap sur les coquillages, part de même signe."""
    rng = np.random.default_rng(graine)
    lignes = []
    for s, g in l.groupby("stat", sort=False):
        r = g.rho.to_numpy()
        b = np.median(rng.choice(r, size=(n_boot, len(r))), axis=1)
        med = float(np.median(r))
        lignes.append(dict(stat=s, coquillages=len(r), mediane=round(med, 3), bas=round(float(np.percentile(b, 2.5)), 3),
                           haut=round(float(np.percentile(b, 97.5)), 3), meme_signe=round(float((np.sign(r) == np.sign(med)).mean()), 3)))
    return pd.DataFrame(lignes)


def grossissements(v: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par coquillage : probabilité moyenne du bon taxon à chaque grossissement, moins la moyenne du coquillage."""
    t = v.groupby(["id_ind", "grossissement"]).p_vrai.mean().unstack()
    return t.sub(t.mean(axis=1), axis=0).round(4).reset_index()


def main() -> None:
    v = pd.read_csv(Path("reports") / "explo" / "votes_images.csv", dtype={"id_ind": str})
    im = pd.read_csv(Path("reports") / "explo" / "images.csv", dtype={"id_ind": str})
    im = im[im.jeu == "etudiants"][["id_ind", "nom_image", *STATS]]
    sorties, sorties_g = [], []
    for niveau in ("classe", "ordre"):
        ref = pd.read_csv(Path("reports") / "preds" / f"{REF_PREDS[niveau]}.csv", dtype={"id_ind": str})
        notes = set(ref.id_ind[ref.evalue.astype(bool)])
        x = v[(v.niveau == niveau) & v.id_ind.isin(notes)].merge(im, on=["id_ind", "nom_image"], how="left")
        l = liens(x)
        l.insert(0, "niveau", niveau)
        sorties.append(l)
        r = resume(l)
        print(f"QUELLES_IMAGES {niveau} ({x.id_ind.nunique()} coquillages){NL}{r.to_string(index=False)}", flush=True)
        g = grossissements(x)
        g.insert(0, "niveau", niveau)
        sorties_g.append(g)
        cols = [c for c in g.columns if c.startswith("200x")]
        rng = np.random.default_rng(0)
        for c in cols:
            a = g[c].to_numpy()
            b = rng.choice(a, size=(2000, len(a))).mean(axis=1)
            print(f"  {c} : écart moyen {a.mean():+.3f} [{np.percentile(b, 2.5):+.3f} ; {np.percentile(b, 97.5):+.3f}], positif pour {int((a > 0).sum())}/{len(a)}", flush=True)
    pd.concat(sorties, ignore_index=True).to_csv(Path("reports") / "explo" / "quelles_images.csv", index=False, lineterminator=NL)
    pd.concat(sorties_g, ignore_index=True).to_csv(Path("reports") / "explo" / "quelles_images_grossissements.csv", index=False, lineterminator=NL)
    print("QUELLES_IMAGES_OK", flush=True)


if __name__ == "__main__":
    main()
