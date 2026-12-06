"""Combien d'images pour que la réponse d'un coquillage ne change plus ?

Entrée : `reports/explo/votes_probas_<niveau>.csv` (`python -m nacre.eval.votes`), les probabilités par image du modèle de
référence, appris sans le lot du coquillage. On tire n images du coquillage, sans remise, on refait la moyenne des
probabilités et on regarde si la réponse est celle obtenue avec toutes ses images. Rien n'est réappris : c'est la stabilité
de la réponse au moment du test, pas un score (la réponse complète peut être fausse).

    python -m nacre.eval.images_necessaires          # écrit reports/explo/images_necessaires.csv
    python -m nacre.eval.images_necessaires --jury   # même chose sur les images du jury (votes --jury), sans étiquette
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .votes import REF_PREDS

TAILLES = (1, 2, 3, 5, 9, 15)
NL = chr(10)


def stabilite(v: pd.DataFrame, tailles=TAILLES, tirages: int = 500, graine: int = 0) -> pd.DataFrame:
    """Une ligne par (coquillage, n) : part des tirages de n images qui redonnent la réponse complète."""
    cols = [c for c in v.columns if c.startswith("p_")]
    rng = np.random.default_rng(graine)
    lignes = []
    for ident, g in v.groupby("id_ind", sort=False):
        P = g[cols].to_numpy()
        complet = int(P.mean(0).argmax())
        vrai = g.vrai.iloc[0]
        for n in tailles:
            if n >= len(P):
                continue
            meme = 0
            for _ in range(tirages):
                idx = rng.choice(len(P), size=n, replace=False)
                meme += int(P[idx].mean(0).argmax() == complet)
            lignes.append(dict(id_ind=ident, lot=int(g.lot.iloc[0]), vrai=vrai, reponse=cols[complet][2:],
                               juste=cols[complet][2:] == vrai, marge=round(float(np.sort(P.mean(0))[-1] - np.sort(P.mean(0))[-2]), 4),
                               images=len(P), n=n, stabilite=round(meme / tirages, 4)))
    return pd.DataFrame(lignes)


def main() -> None:
    import sys

    if "--jury" in sys.argv[1:]:  # images du jury : aucune étiquette, on regarde seulement si la réponse tient au tirage
        sorties = []
        for niveau in ("classe", "ordre"):
            v = pd.read_csv(Path("reports") / "explo" / f"votes_probas_jury_{niveau}.csv", dtype={"id_ind": str}).fillna({"vrai": ""})
            s = stabilite(v).drop(columns=["vrai", "juste"])
            s.insert(0, "niveau", niveau)
            sorties.append(s)
        d = pd.concat(sorties, ignore_index=True)
        d.to_csv(Path("reports") / "explo" / "images_necessaires_jury.csv", index=False, lineterminator=NL)
        print(d.pivot(index=["niveau", "id_ind", "reponse", "marge", "images"], columns="n", values="stabilite").to_string(), flush=True)
        return
    sorties = []
    for niveau in ("classe", "ordre"):
        v = pd.read_csv(Path("reports") / "explo" / f"votes_probas_{niveau}.csv", dtype={"id_ind": str})
        s = stabilite(v)
        s.insert(0, "niveau", niveau)
        # à l'ordre, cinq coquillages ont un ordre présent dans un seul lot : le juge les lit sans les noter
        ref = pd.read_csv(Path("reports") / "preds" / f"{REF_PREDS[niveau]}.csv", dtype={"id_ind": str})
        notes = set(ref.id_ind[ref.evalue.astype(bool)])
        s.insert(5, "evalue", s.id_ind.isin(notes))
        sorties.append(s)
        for n, g in s.groupby("n"):
            print(f"IMAGES {niveau} n={n:2d} : {len(g)} coquillages ; stables à 95 % : {int((g.stabilite >= 0.95).sum())} ; "
                  f"médiane {g.stabilite.median():.2f} ; minimum {g.stabilite.min():.2f} ({g.id_ind[g.stabilite.idxmin()]})", flush=True)
    d = pd.concat(sorties, ignore_index=True)
    d.to_csv(Path("reports") / "explo" / "images_necessaires.csv", index=False, lineterminator="\n")
    print(f"IMAGES_OK {len(d)} lignes", flush=True)


if __name__ == "__main__":
    main()
