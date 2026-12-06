"""Abstention calibrée : ensembles de prédiction conformes à partir des prédictions hors-pli du juge.

    PYTHONPATH=src python -m nacre.eval.conforme --preds classe=R54 ordre=R56 famille=R75 genre=R77 espece=R78

Principe (prédiction conforme « split », score = 1 - probabilité du vrai taxon) :
- les probabilités hors-pli d'un coquillage viennent d'un modèle qui n'a jamais vu son lot : elles sont dans la
  situation d'un coquillage nouveau ;
- on prend le quantile q des scores des coquillages de calibration, au rang ceil((n + 1)(1 - alpha)) ;
- l'ensemble de prédiction d'un coquillage = tous les taxons de probabilité >= 1 - q ;
- un seul taxon dans l'ensemble : le modèle tranche. Plusieurs : il hésite entre ceux-là (« Pteriida ou Trochida »),
  ce qui reste une information. Aucun : rien ne ressemble assez à ce qu'il connaît.
Garantie : le vrai taxon est dans l'ensemble avec une probabilité >= 1 - alpha, si les coquillages sont
échangeables. Ici ils viennent par lots : on calibre donc sans le lot du coquillage (jamais de calibration sur son
propre lot), et on donne aussi la variante prudente où l'unité est le lot (score du lot = son pire coquillage).
Avec n unités de calibration, il faut n >= 1/alpha - 1 (9 pour 90 %) : en dessous, l'ensemble contient tout.

Les coquillages « non évalués » d'un découpage par lot sont ceux dont le taxon n'existe que dans leur lot : le modèle
ne pouvait pas le proposer. Ils servent de test en monde ouvert (taxon inconnu) : un ensemble à un seul taxon y est
forcément une fausse certitude.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ALPHAS = (0.05, 0.10, 0.20)


def quantile_conforme(scores, alpha: float) -> float:
    """Quantile conforme : score de rang ceil((n + 1)(1 - alpha)) ; infini si n est trop petit pour ce niveau."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-9)
    return float("inf") if k > len(s) or len(s) == 0 else float(s[k - 1])


def colonnes_probas(preds: pd.DataFrame) -> list[str]:
    return [c for c in preds.columns if c.startswith("p_")]


def scores(preds: pd.DataFrame) -> pd.Series:
    """1 - probabilité du vrai taxon (seulement pour les coquillages évalués)."""
    cols = colonnes_probas(preds)
    P = preds[cols].to_numpy()
    j = [cols.index(f"p_{v}") if f"p_{v}" in cols else -1 for v in preds["vrai"]]
    return pd.Series([1 - P[i, k] if k >= 0 else np.nan for i, k in enumerate(j)], index=preds.index)


def ensemble(ligne: pd.Series, q: float, cols: list[str]) -> list[str]:
    return [c[2:] for c in cols if 1 - ligne[c] <= q + 1e-12]


def hors_lot(preds: pd.DataFrame, alpha: float, unite: str = "coquillage") -> pd.DataFrame:
    """Ensembles conformes de chaque coquillage, calibrés sur les autres lots. unite : « coquillage » ou « lot »."""
    cols, s = colonnes_probas(preds), scores(preds)
    lignes = []
    for lot, bloc in preds.groupby("lot", sort=False):
        cal = preds["evalue"] & (preds["lot"] != lot)
        sc = s[cal] if unite == "coquillage" else s[cal].groupby(preds.loc[cal, "lot"]).max()
        q = quantile_conforme(sc, alpha)
        for _, r in bloc.iterrows():
            e = ensemble(r, q, cols)
            lignes.append(dict(id_ind=r["id_ind"], lot=lot, niveau=r["niveau"], vrai=r["vrai"], evalue=bool(r["evalue"]),
                               predit=r["predit"], proba_max=r["proba_max"], alpha=alpha, unite=unite, n_calibration=len(sc),
                               seuil_proba=round(1 - q, 4) if np.isfinite(q) else 0.0,
                               ensemble=" | ".join(e), taille=len(e), couvert=r["vrai"] in e))
    return pd.DataFrame(lignes)


def resume(d: pd.DataFrame) -> dict:
    """Couverture, taille et part de réponses tranchées sur les évalués ; fausses certitudes sur les taxons inconnus."""
    e, inc = d[d["evalue"]], d[~d["evalue"]]
    seul = e["taille"] == 1
    return dict(
        niveau=d["niveau"].iloc[0], alpha=d["alpha"].iloc[0], unite=d["unite"].iloc[0], n=len(e),
        n_calibration=int(d["n_calibration"].median()), couverture=round(e["couvert"].mean(), 3),
        taille_moyenne=round(e["taille"].mean(), 2), part_tranchee=round(seul.mean(), 3),
        part_hesitation=round((e["taille"] > 1).mean(), 3), part_vide=round((e["taille"] == 0).mean(), 3),
        justes_parmi_tranchees=round((e["couvert"] & seul).sum() / max(seul.sum(), 1), 3), n_tranchees=int(seul.sum()),
        n_taxon_inconnu=len(inc), fausses_certitudes=int((inc["taille"] == 1).sum()),
    )


def risque_couverture(preds: pd.DataFrame) -> pd.DataFrame:
    """Courbe risque-couverture : on garde les coquillages les plus sûrs d'abord (proba_max décroissante)."""
    e = preds[preds["evalue"]].sort_values("proba_max", ascending=False)
    faux = (e["vrai"] != e["predit"]).to_numpy()
    k = np.arange(1, len(e) + 1)
    return pd.DataFrame(dict(niveau=e["niveau"].iloc[0], gardes=k, part_gardee=k / len(e), seuil=e["proba_max"].to_numpy(),
                             erreurs=np.cumsum(faux), risque=np.cumsum(faux) / k))


def jury(probas: pd.DataFrame, preds: dict[str, pd.DataFrame], alpha: float, unite: str) -> pd.DataFrame:
    """Ensembles conformes des coquillages du jury : quantile sur tous les coquillages hors-pli du jeu étudiants."""
    lignes = []
    for niveau, p in preds.items():
        e = p[p["evalue"]]
        s = scores(e)
        q = quantile_conforme(s if unite == "coquillage" else s.groupby(e["lot"]).max(), alpha)
        for i, bloc in probas[probas["niveau"] == niveau].groupby("id_ind", sort=False):
            ens = bloc[1 - bloc["proba"] <= q + 1e-12].sort_values("proba", ascending=False)
            lignes.append(dict(id_ind=i, niveau=niveau, alpha=alpha, unite=unite, seuil_proba=round(1 - q, 4) if np.isfinite(q) else 0.0,
                               ensemble=" | ".join(f"{t} ({v:.2f})" for t, v in zip(ens["taxon"], ens["proba"])),
                               taille=len(ens), n_taxons=len(bloc)))
    return pd.DataFrame(lignes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds", nargs="+", required=True, help="niveau=R## (prédictions hors-pli du juge, reports/preds)")
    p.add_argument("--dossier", type=Path, default=Path("reports/preds"))
    p.add_argument("--alpha", type=float, default=0.10, help="niveau retenu pour les tableaux par coquillage et le jury")
    p.add_argument("--unite", default="coquillage", choices=["coquillage", "lot"])
    p.add_argument("--jury", type=Path, default=Path("reports/predictions_jury_probas.csv"))
    p.add_argument("--sortie", type=Path, default=Path("reports"))
    a = p.parse_args()

    preds = {}
    for item in a.preds:
        niveau, r = item.split("=")
        preds[niveau] = pd.read_csv(a.dossier / f"{r}.csv").assign(source=r)
    lignes, details, courbes = [], [], []
    for niveau, d in preds.items():
        courbes.append(risque_couverture(d))
        for alpha in ALPHAS:
            for unite in ("coquillage", "lot"):
                h = hors_lot(d, alpha, unite)
                lignes.append(resume(h) | {"source": d["source"].iloc[0]})
                if abs(alpha - a.alpha) < 1e-9 and unite == a.unite:
                    details.append(h)
    res = pd.DataFrame(lignes)
    res.to_csv(a.sortie / "abstention.csv", index=False)
    pd.concat(details).to_csv(a.sortie / "abstention_coquillages.csv", index=False)
    pd.concat(courbes).round(4).to_csv(a.sortie / "abstention_risque.csv", index=False)
    print(res.to_string(index=False))
    if a.jury.exists():
        j = jury(pd.read_csv(a.jury), preds, a.alpha, a.unite)
        j.to_csv(a.sortie / "abstention_jury.csv", index=False)
        print(j.to_string(index=False))


if __name__ == "__main__":
    main()
