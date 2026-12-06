"""Écarts appariés de la courbe d'exposition : mêmes coquillages, mêmes images de test, deux modèles.

    PYTHONPATH=src python -m nacre.eval.ecarts_exposition        (écrit reports/exposition_comparaisons.csv)

Pour chaque gain de luminosité des images de test (x 0,5 à x 1,5) et chaque niveau, par lot :
  durci - origine     le modèle appris aussi sur des copies modifiées, contre le modèle appris sur les images d'origine ;
  norme - origine     la description en gris normalisé par tuile, contre la description d'origine (gains x 1,3 et x 1,5) ;
  origine - référence ce que le modèle d'origine perd à ce gain (référence : images telles quelles, R54 et R56).
Rien n'est rejugé : les lignes viennent de memory/RESULTS.md, les prédictions de reports/preds, l'écart de `juge.comparer`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .figures_nuit import ID_REF, REF_F, resultats, une
from .juge import comparer

M = "tile224-r1-n16-mid-meanpatch xtous"
C_ORIG = "logreg C=1 appris sur les images d'origine, testé sur les images perturbées"
C_TOUT = "logreg C=1 appris sur les images d'origine et leurs copies assombries, éclaircies, teintées et floutées"
C_NORM = "logreg C=1 appris sur les images d'origine en gris normalisé, testé sur les images perturbées puis normalisées"
GAINS = [(0.5, "gain050"), (0.7, "sombre"), (1.0, None), (1.15, "gain115"), (1.3, "clair"), (1.5, "gain150")]
NORME = {1.0: ("dinov2reg-b-grisnorm " + M, "logreg C=1"), 1.3: ("dinov2reg-b-clairnorm " + M, C_NORM), 1.5: ("dinov2reg-b-gain150norm " + M, C_NORM)}


def ligne(r: pd.DataFrame, niveau: str, modele: str, gain: float, nom: str | None):
    if modele == "norme":
        return une(r, niveau, *NORME[gain]) if gain in NORME else None
    if nom is None:
        return une(r, niveau, REF_F) if modele == "origine" else une(r, niveau, REF_F, C_TOUT)
    f = f"dinov2reg-b-{nom} {M}"
    return une(r, niveau, f, C_ORIG) if modele == "origine" else une(r, niveau, f, C_TOUT + ", testé sur les images perturbées")


def preds(rid: str) -> pd.DataFrame:
    return pd.read_csv(Path("reports") / "preds" / f"{rid}.csv", dtype={"id_ind": str})


def main() -> None:
    r = resultats()
    sortie = []
    for niveau in ("classe", "ordre"):
        for gain, nom in GAINS:
            o = ligne(r, niveau, "origine", gain, nom)
            paires = [("durci - origine", o, ligne(r, niveau, "durci", gain, nom)), ("norme - origine", o, ligne(r, niveau, "norme", gain, nom))]
            if nom is not None:
                paires.append(("origine - référence", r[r.id == ID_REF[niveau]].iloc[0], o))
            for quoi, a, b in paires:
                if a is None or b is None:
                    continue
                c = comparer(preds(a.id), preds(b.id))
                sortie.append(dict(niveau=niveau, gain=gain, comparaison=quoi, a=a.id, b=b.id, bal_a=a.bal, bal_b=b.bal,
                                   difference=round(c["difference"], 3), ic_bas=round(c["ic"][0], 3), ic_haut=round(c["ic"][1], 3),
                                   net=bool(c["ic"][0] > 0 or c["ic"][1] < 0)))
    t = pd.DataFrame(sortie)
    t.to_csv(Path("reports") / "exposition_comparaisons.csv", index=False, lineterminator="\n")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
