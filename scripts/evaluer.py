"""Évalue la recette du modèle par coquillage, en mettant chaque lot de côté à son tour.

    PYTHONPATH=src python scripts/evaluer.py --racine <jeu à 28 coquillages> --cache cache

Pour chaque rang : exactitude équilibrée avec son intervalle (bootstrap sur les coquillages), nombre de coquillages
justes et liste des coquillages mal lus. Rien n'est écrit : c'est une lecture, pas un entraînement.
Le fichier .joblib livré est appris sur tous les coquillages ; ces scores estiment la recette, pas le fichier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nacre.data import NIVEAUX, charger_tableau, table_individus
from nacre.eval.juge import evaluer
from nacre.micro.experiences import charger_spec
from nacre.taxo.pipeline import SPEC


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--split", default="lot", choices=["lot", "ind"], help="lot : un lot mis de côté ; ind : un coquillage mis de côté")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache, a.spec)
    print(f"{ind['id_ind'].nunique()} coquillages, {len(X)} images ; description : {a.spec} ; découpage par {a.split}")
    for niveau in NIVEAUX:
        try:
            res = evaluer(meta, X, ind, niveau, a.split, n_boot=2000, n_jobs=a.jobs)
        except ValueError as e:
            print(f"{niveau:8s} non évaluable : {e}")
            continue
        e = res.preds[res.preds["evalue"]]
        faux = e[e["vrai"] != e["predit"]]
        print(f"{niveau:8s} exactitude équilibrée {res.bal_acc:.2f} [{res.ic[0]:.2f} – {res.ic[1]:.2f}] ; "
              f"{int((e['vrai'] == e['predit']).sum())}/{len(e)} coquillages justes ; mal lus : "
              + (", ".join(f"{i} ({v} lu {q}, {pm:.2f})" for i, v, q, pm in zip(faux["id_ind"], faux["vrai"], faux["predit"], faux["proba_max"])) or "aucun"))


if __name__ == "__main__":
    main()
