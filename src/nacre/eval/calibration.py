"""Quand le modèle dit 0,7, a-t-il raison sept fois sur dix ? Diagramme de fiabilité par coquillage.

Entrée : les prédictions hors-pli consignées (`reports/preds/R##.csv`, une ligne par coquillage). Deux lectures : la référence
seule (R54, R56), et tous les essais par lot sur les images d'origine réunis. Les essais partagent les mêmes coquillages :
l'intervalle vient d'un bootstrap sur les coquillages, tous les essais d'un coquillage tirés ensemble. Rien n'est réappris.

    python -m nacre.eval.calibration      # écrit reports/calibration.csv et reports/calibration_reference.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NL = chr(10)
BORNES = {"classe": (0.5, 0.6, 0.7, 0.8, 0.9, 1.0001), "ordre": (0.33, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)}


def lectures(niveau: str) -> pd.DataFrame:
    """Une ligne par (essai, coquillage noté) : probabilité du taxon désigné, lecture juste ou non."""
    from .figures_nuit import resultats

    r = resultats()
    r = r[(r.split == "lot") & (r.niveau == niveau) & ~r.classifieur.str.contains("perturb")]
    morceaux = []
    for ident in r.id:
        f = Path("reports") / "preds" / f"{ident}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f, dtype={"id_ind": str})
        p = p[p.evalue.astype(bool)]
        morceaux.append(pd.DataFrame(dict(essai=ident, id_ind=p.id_ind, proba=p.proba_max, juste=(p.predit == p.vrai).astype(float))))
    return pd.concat(morceaux, ignore_index=True)


def fiabilite(d: pd.DataFrame, bornes, n_boot: int = 2000, graine: int = 0) -> pd.DataFrame:
    """Par tranche de probabilité : effectif, probabilité moyenne, part de lectures justes et son intervalle
    (bootstrap sur les coquillages)."""
    rng = np.random.default_rng(graine)
    ids = d.id_ind.unique()
    tranche = np.digitize(d.proba.to_numpy(), bornes[1:-1])
    d = d.assign(tranche=tranche)
    # sommes par (coquillage, tranche), pour rééchantillonner les coquillages sans relire les lignes
    n_t = len(bornes) - 1
    S = np.zeros((len(ids), n_t)); N = np.zeros((len(ids), n_t)); P = np.zeros((len(ids), n_t))
    pos = {i: k for k, i in enumerate(ids)}
    for (ident, t), g in d.groupby(["id_ind", "tranche"]):
        S[pos[ident], t], N[pos[ident], t], P[pos[ident], t] = g.juste.sum(), len(g), g.proba.sum()
    tir = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = S[tir].sum(1) / N[tir].sum(1)
    lignes = []
    for t in range(n_t):
        n = N[:, t].sum()
        if n == 0:
            continue
        b = boot[:, t][~np.isnan(boot[:, t])]
        lignes.append(dict(bas_tranche=bornes[t], haut_tranche=min(bornes[t + 1], 1.0), lectures=int(n), coquillages=int((N[:, t] > 0).sum()),
                           proba_moyenne=round(P[:, t].sum() / n, 3), part_juste=round(S[:, t].sum() / n, 3),
                           ic_bas=round(float(np.percentile(b, 2.5)), 3), ic_haut=round(float(np.percentile(b, 97.5)), 3)))
    return pd.DataFrame(lignes)


def ecart_moyen(d: pd.DataFrame, bornes) -> float:
    """Écart moyen de calibration : |part juste − probabilité moyenne| par tranche, pondéré par l'effectif."""
    t = np.digitize(d.proba.to_numpy(), bornes[1:-1])
    g = d.assign(t=t).groupby("t").agg(n=("juste", "size"), a=("juste", "mean"), p=("proba", "mean"))
    return float((g.n * (g.a - g.p).abs()).sum() / g.n.sum())


def main() -> None:
    from .figures_nuit import ID_REF

    sorties, refs = [], []
    for niveau in ("classe", "ordre"):
        d = lectures(niveau)
        f = fiabilite(d, BORNES[niveau])
        f.insert(0, "niveau", niveau)
        sorties.append(f)
        ref = d[d.essai == ID_REF[niveau]].copy()
        ref.insert(0, "niveau", niveau)
        refs.append(ref)
        rng = np.random.default_rng(0)
        e = ecart_moyen(ref, BORNES[niveau])
        b = [ecart_moyen(ref.iloc[rng.integers(0, len(ref), len(ref))], BORNES[niveau]) for _ in range(2000)]
        print(f"CALIBRATION {niveau} : {d.essai.nunique()} essais, {len(d)} lectures ; référence {ID_REF[niveau]} : confiance moyenne {ref.proba.mean():.3f}, "
              f"part juste {ref.juste.mean():.3f}, écart moyen de calibration {e:.3f} [{np.percentile(b, 2.5):.3f} ; {np.percentile(b, 97.5):.3f}]", flush=True)
        print(f.to_string(index=False), flush=True)
    pd.concat(sorties, ignore_index=True).to_csv(Path("reports") / "calibration.csv", index=False, lineterminator=NL)
    pd.concat(refs, ignore_index=True).to_csv(Path("reports") / "calibration_reference.csv", index=False, lineterminator=NL)
    print("CALIBRATION_OK", flush=True)


if __name__ == "__main__":
    main()
