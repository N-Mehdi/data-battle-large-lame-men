"""Sensibilité des réponses rendues au tirage des coquillages de calibrage (aucun score, aucune étiquette du jury).

    PYTHONPATH=src python -m nacre.taxo.seuils [--modele modeles/nacre_micro.joblib] [--probas reports/predictions_jury_probas.csv]

Les seuils conformes se lisent sur 7 à 27 coquillages : à 90 %, le seuil de l'ordre est la probabilité du deuxième coquillage
le plus mal lu sur 19. Question : si l'on avait eu d'autres coquillages de calibrage, la réponse rendue serait-elle la même ?
On retire au sort, avec remise, les scores de calibrage de chaque niveau (bootstrap), on relit les ensembles conformes des
coquillages du jury avec ces seuils, puis la même règle de réponse (réflectance comprise). Les probabilités du modèle ne
changent pas : seule la règle d'arrêt est rejouée. Tout se fait sans image : modèle sauvé et probabilités déjà écrites.
Sortie : reports/stabilite_seuils.csv (une ligne par coquillage et par réponse obtenue, avec sa part des tirages).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import ensembles
from .reponse import repondre


def rejouer(paquet: dict, probas: pd.DataFrame, iridescence: dict, alpha: float = 0.10, n: int = 2000, graine: int = 0) -> pd.DataFrame:
    regle = dict(paquet["regle_macro"], iridescence=iridescence)

    def reponses(calibrage: dict) -> dict:
        ens = ensembles(probas, calibrage, alpha)
        return {i: repondre(i, bloc, paquet["parents"], regle)["reponse"] for i, bloc in ens.groupby("id_ind", sort=False)}

    rendu = reponses(paquet["calibrage"])
    rng = np.random.default_rng(graine)
    comptes = {i: Counter() for i in rendu}
    for _ in range(n):
        cal = {niv: dict(c, scores=sorted(rng.choice(c["scores"], len(c["scores"]), replace=True).tolist())) for niv, c in paquet["calibrage"].items()}
        for i, r in reponses(cal).items():
            comptes[i][r] += 1
    lignes = [dict(id_ind=i, reponse=r, part=round(k / n, 4), rendue=(r == rendu[i]), n_tirages=n, alpha=alpha)
              for i, c in comptes.items() for r, k in c.most_common()]
    return pd.DataFrame(lignes)


def main() -> None:
    import joblib

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", type=Path, default=Path("modeles/nacre_micro.joblib"))
    p.add_argument("--probas", type=Path, default=Path("reports/predictions_jury_probas.csv"))
    p.add_argument("--macro", type=Path, default=Path("reports/macro_couleur_angle.csv"))
    p.add_argument("--sortie", type=Path, default=Path("reports/stabilite_seuils.csv"))
    p.add_argument("--tirages", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.10)
    a = p.parse_args()
    paquet = joblib.load(a.modele)
    probas = pd.read_csv(a.probas, dtype={"id_ind": str})
    irid = {}
    if a.macro.exists():
        m = pd.read_csv(a.macro, dtype={"id_ind": str}).groupby("id_ind")["iridescence"].first().round(2)
        irid = {i: float(v) for i, v in m.items() if i in set(probas["id_ind"])}
    d = rejouer(paquet, probas, irid, a.alpha, a.tirages)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.sortie, index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print(d.to_string(index=False))
    print("SEUILS_ECRITS", a.sortie)


if __name__ == "__main__":
    main()
