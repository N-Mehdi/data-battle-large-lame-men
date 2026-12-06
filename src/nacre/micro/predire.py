"""Prédictions sur un jeu sans labels (dataset_jury) : modèle hiérarchique entraîné sur tout dataset_etudiants.

    PYTHONPATH=src python -m nacre.micro.predire --train <...>/dataset_etudiants --cache-train ~/work/cache \\
        --test <...>/dataset_jury --cache-test ~/work/cache/jury --sortie reports/predictions_jury.csv

Les seuils d'arrêt par niveau sont fixés sur les prédictions hors-pli du jeu d'entraînement (découpage par lot
quand il est évaluable, sinon par coquillage) : plus petit seuil au-dessus duquel au moins 90 % des coquillages
gardés sont bien classés. Le jeu de test ne sert à aucun réglage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import NIVEAUX, charger_tableau, table_individus
from nacre.eval import evaluer
from nacre.taxo import ModeleHierarchique, nouveaute

from .experiences import charger_spec


def seuil_fiable(preds: pd.DataFrame, cible: float = 0.9, plancher: float = 0.5) -> tuple[float, float]:
    """Plus petit seuil sur proba_max tel que la précision des coquillages gardés soit ≥ cible. Renvoie (seuil, part gardée)."""
    p = preds[preds["evalue"]].sort_values("proba_max")
    juste = (p["vrai"] == p["predit"]).to_numpy()
    for k in range(len(p)):
        if p["proba_max"].iloc[k] >= plancher and juste[k:].mean() >= cible:
            return float(p["proba_max"].iloc[k]), float((len(p) - k) / len(p))
    return 1.0, 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--cache-train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--cache-test", type=Path, required=True)
    p.add_argument("--spec", default="dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous")
    p.add_argument("--sortie", type=Path, default=Path("reports/predictions_jury.csv"))
    p.add_argument("--jobs", type=int, default=7)
    a = p.parse_args()

    ind = table_individus(charger_tableau(a.train))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache_train, a.spec)
    seuils, lignes = {}, []
    for niveau in NIVEAUX:
        for split in ("lot", "ind"):
            try:
                res = evaluer(meta, X, ind, niveau, split, n_boot=0, n_jobs=a.jobs)
            except ValueError:
                continue
            seuils[niveau], gardes = seuil_fiable(res.preds)
            lignes.append(f"{niveau} : seuil {seuils[niveau]:.2f} (hors-pli par {split}, {gardes:.0%} des coquillages gardés, "
                          f"bal_acc sans seuil {res.bal_acc:.2f}, classes {res.classes_evaluees})")
            break
    print("\n".join(lignes))

    modele = ModeleHierarchique(seuils=seuils).fit(meta, X, ind)
    meta_t, X_t = charger_spec(a.cache_test, a.spec)
    pred = modele.predict(meta_t, X_t)
    pred = pred.merge(nouveaute(meta, X, ind, meta_t, X_t), on="id_ind")
    pred.insert(1, "n_images", pred["id_ind"].map(meta_t.groupby("id_ind").size()))
    # Probabilités complètes par niveau (format long), pour les ensembles de prédiction conformes.
    longues = [pr.rename_axis("id_ind").reset_index().melt("id_ind", var_name="taxon", value_name="proba").assign(niveau=n)
               for n, pr in modele.probas(meta_t, X_t).items()]
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(longues)[["id_ind", "niveau", "taxon", "proba"]].round(4).to_csv(
        a.sortie.with_name(a.sortie.stem + "_probas.csv"), index=False)
    pred.to_csv(a.sortie, index=False)
    a.sortie.with_suffix(".txt").write_text(
        f"features : {a.spec}\nclassifieur : standardisation + régression logistique C=1, un par niveau\n" + "\n".join(lignes) + "\n",
        encoding="utf-8")
    print(pred.to_string())


if __name__ == "__main__":
    main()
