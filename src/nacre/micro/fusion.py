"""Fusions micro, toutes passées par le juge commun.

- précoce : on concatène les descriptions (plusieurs sorties du réseau, plusieurs extracteurs) et on apprend
  un seul classifieur ;
- tardive : un classifieur par bloc (une sortie, un grossissement, un extracteur) et on moyenne les
  log-probabilités (« produit d'experts »). Chaque bloc pèse autant, quelle que soit sa dimension.

    PYTHONPATH=src python -m nacre.micro.fusion --racine <...>/dataset_etudiants --cache ~/work/cache --consigner \
        --reglages tile224-r1-n16 tile224-r1-n0 [--avec texture:tile224-r1-n16-lbp dinov2reg-l:tile224-r1-n16-mid-meanpatch]
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import NIVEAUX, charger_tableau, table_individus
from nacre.eval.juge import classifieur_defaut, consigner, evaluer
from nacre.micro.experiences import charger_spec

SORTIES = ["cls", "meanpatch", "mid-meanpatch"]
TARDIVE = "fusion tardive (logreg C=1 par bloc)"


class FusionTardive:
    """Un classifieur par bloc de colonnes ; probabilité finale = moyenne géométrique normalisée."""

    def __init__(self, tailles: list[int], fabrique=classifieur_defaut):
        self.tailles, self.fabrique = list(tailles), fabrique

    def _blocs(self, X):
        bornes = np.cumsum([0] + self.tailles)
        assert bornes[-1] == X.shape[1], "la somme des tailles de blocs doit valoir le nombre de colonnes"
        return [X[:, a:b] for a, b in zip(bornes[:-1], bornes[1:])]

    def fit(self, X, y):
        self.modeles_ = [self.fabrique().fit(B, y) for B in self._blocs(np.asarray(X))]
        self.classes_ = self.modeles_[0].classes_
        return self

    def predict_proba(self, X):
        logp = np.mean([np.log(m.predict_proba(B) + 1e-9) for m, B in zip(self.modeles_, self._blocs(np.asarray(X)))], axis=0)
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def aligner(blocs: list[tuple[pd.DataFrame, np.ndarray]]) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Met les blocs sur les mêmes lignes (même image ou même zone) et les concatène."""
    cles = [c for c in ("id_ind", "piece", "nom_image", "zone") if all(c in m.columns for m, _ in blocs)]
    base = blocs[0][0][cles].assign(i0=np.arange(len(blocs[0][0])))
    for k, (m, _) in enumerate(blocs[1:], 1):
        base = base.merge(m[cles].assign(**{f"i{k}": np.arange(len(m))}), on=cles)
    X = np.concatenate([X[base[f"i{k}"].to_numpy()] for k, (_, X) in enumerate(blocs)], axis=1)
    meta = blocs[0][0].iloc[base["i0"].to_numpy()].reset_index(drop=True)
    return meta, X, [X_.shape[1] for _, X_ in blocs]


def configurations(a) -> list[tuple[str, str, list[str], bool, int | None]]:
    """(texte pour RESULTS, mode, specs à charger, tardive ?, nb de blocs égaux si un seul spec)."""
    out = []
    for r in ([] if a.sans_base else a.reglages):
        specs = [f"{a.extracteur}:{r}-{s}:tous" for s in SORTIES]
        nom = f"{a.extracteur} {r}-[{'+'.join(SORTIES)}] xtous"
        out += [(nom, "tous", specs, False, None), (nom, "tous", specs, True, None)]
        out.append((f"{a.extracteur} {r}-mid-meanpatch xconcat", "concat", [f"{a.extracteur}:{r}-mid-meanpatch:concat"], True, 3))
    ref = f"{a.extracteur}:{a.reglages[0]}-mid-meanpatch:tous"
    for extra in a.avec:
        e, v = extra.split(":")
        nom = f"[{a.extracteur} {a.reglages[0]}-mid-meanpatch + {e} {v}] xtous"
        out += [(nom, "tous", [ref, f"{e}:{v}:tous"], False, None), (nom, "tous", [ref, f"{e}:{v}:tous"], True, None)]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--extracteur", default="dinov2reg-b")
    p.add_argument("--reglages", nargs="+", default=["tile224-r1-n16"])
    p.add_argument("--avec", nargs="*", default=[], help="autres descriptions à fusionner avec la référence, « extracteur:variante »")
    p.add_argument("--sans-base", action="store_true", help="ne refaire que les fusions de --avec")
    p.add_argument("--niveaux", nargs="+", default=list(NIVEAUX))
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--consigner", action="store_true")
    a = p.parse_args()

    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0]
    for nom, mode, specs, tardive, n_egaux in configurations(a):
        try:
            meta, X, tailles = aligner([charger_spec(a.cache, s) for s in specs])
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
            continue
        if n_egaux:
            tailles = [X.shape[1] // n_egaux] * n_egaux
        clf = partial(FusionTardive, tailles) if tardive else classifieur_defaut
        texte = TARDIVE if tardive else "logreg C=1"
        for niveau in a.niveaux:
            for split in ("ind", "lot"):
                try:
                    res = evaluer(meta, X, ind, niveau, split, classifieur=clf, n_jobs=a.jobs)
                except ValueError as e:
                    print(f"[{nom} {niveau} {split}] non évaluable : {e}", flush=True)
                    continue
                rid = ""
                if a.consigner:
                    rid = consigner(res, "micro", "micro", nom, classifieur=texte,
                                    note=f"{len(meta)} lignes, {len(tailles)} blocs {'tardifs' if tardive else 'concaténés'}")
                print(rid, nom, texte, res.resume(), *res.remarques, flush=True)


if __name__ == "__main__":
    main()
