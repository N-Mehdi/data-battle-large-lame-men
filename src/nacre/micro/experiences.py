"""Expériences micro autour de la baseline, toutes consignées par le juge commun.

    PYTHONPATH=src python -m nacre.micro.experiences --racine <...>/dataset_etudiants --cache ~/work/cache --exp fuite --consigner

--exp :
  fuite        T08 : même modèle, découpage par image (faux) vs par coquillage vs par lot
  niveaux      famille, genre, espèce (question 4 du sujet)
  classifieurs comparaison des classifieurs sur features fixées
  agregation   une ligne par image vs une ligne par coquillage (moyenne des images)
  sonde        confondants : statistiques « techniques » (luminosité, couleur, netteté) -> taxon ; features -> lot
  permutation  test de permutation des labels entre coquillages (écrit reports/permutation.csv)
  zones        robustesse : k zones par coquillage seulement (k = 1, 2, 3, 5 ; 3 tirages), référence, par lot
  apprentissage courbe d'apprentissage : 25, 50, 75 % des lots d'entraînement (3 tirages), référence, par lot
  banc         T09 : un extracteur donné (--extracteur) au protocole de la baseline, modes 200x200 / tous / concat
Une spécification de features s'écrit `extracteur:variante:mode`, ex. `dinov2reg-b:tile224-r1-n16-cls:200x200`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import charger_tableau, table_individus
from nacre.eval import consigner, evaluer, permutation_labels
from nacre.eval.classifieurs import CLASSIFIEURS

from .baseline import charger_features, selection, zone

REGLAGE = "tile224-r1-n16"
REFERENCES = [f"dinov2reg-b:{REGLAGE}-cls:200x200", f"dinov2reg-b:{REGLAGE}-mid-meanpatch:tous",
              f"dinov2reg-b:{REGLAGE}-meanpatch:concat"]


def charger_spec(cache: Path, spec: str) -> tuple[pd.DataFrame, np.ndarray]:
    extracteur, variante, mode = spec.split(":")
    meta, X = charger_features(cache, extracteur, variante)
    return selection(meta, X, mode)


def par_coquillage(meta: pd.DataFrame, X: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Une ligne par coquillage : moyenne de ses lignes."""
    df = pd.DataFrame(X).groupby(meta["id_ind"].to_numpy(), sort=False).mean()
    return pd.DataFrame({"id_ind": df.index}), df.to_numpy(np.float32)


class Lanceur:
    def __init__(self, a):
        self.a = a
        self.ind = table_individus(charger_tableau(a.racine))
        self.ind = self.ind[self.ind["n_micro"] > 0].copy()
        self.ind["lot_label"] = "lot" + self.ind["lot"].astype(str)

    def run(self, spec, meta, X, niveau, split, clf="logreg C=1", note="", role="micro", **options):
        try:
            res = evaluer(meta, X, self.ind, niveau, split, classifieur=CLASSIFIEURS[clf], n_jobs=self.a.jobs, **options)
        except ValueError as e:
            print(f"[{spec} {niveau} {split}] non évaluable : {e}", flush=True)
            return None
        rid = ""
        if self.a.consigner:
            extracteur, variante, mode = spec.split(":")
            rid = consigner(res, role, "micro", f"{extracteur} {variante} x{mode}", classifieur=clf,
                            note=f"{len(meta)} lignes" + (f" ; {note}" if note else ""))
        print(rid, spec, clf, res.resume(), *res.remarques, flush=True)
        return res


def exp_fuite(L: Lanceur):
    for spec in REFERENCES[:2]:
        meta, X = charger_spec(L.a.cache, spec)
        for niveau in ("classe", "ordre", "famille", "espece"):
            L.run(spec, meta, X, niveau, "image", note="DÉMO DE FUITE : découpage et score par image, chiffre faux par construction",
                  role="data-juge")


def exp_niveaux(L: Lanceur):
    for spec in REFERENCES:
        meta, X = charger_spec(L.a.cache, spec)
        for niveau in ("famille", "genre", "espece"):
            for split in ("ind", "lot"):
                L.run(spec, meta, X, niveau, split)


def exp_classifieurs(L: Lanceur):
    for spec in REFERENCES[:2]:
        meta, X = charger_spec(L.a.cache, spec)
        for clf in CLASSIFIEURS:
            if clf == "logreg C=1":
                continue  # déjà dans la baseline
            for niveau in ("classe", "ordre"):
                for split in ("ind", "lot"):
                    L.run(spec, meta, X, niveau, split, clf=clf)


def exp_agregation(L: Lanceur):
    for spec in REFERENCES:
        meta, X = par_coquillage(*charger_spec(L.a.cache, spec))
        for clf in ("logreg C=1", "prototypes cosinus"):
            for niveau in ("classe", "ordre"):
                for split in ("ind", "lot"):
                    L.run(spec, meta, X, niveau, split, clf=clf, note="une ligne par coquillage (moyenne de ses images)")


def exp_sonde(L: Lanceur):
    # 1. Des grandeurs techniques suffisent-elles à prédire le taxon ?
    for mode in ("200x200", "tous"):
        spec = f"texture:{REGLAGE}-stats:{mode}"
        meta, X = charger_spec(L.a.cache, spec)
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(spec, meta, X, niveau, split, role="data-juge",
                      note="SONDE DE CONFONDANTS : luminosité, contraste, couleur moyenne, netteté seulement")
    # 2. Les features reconnaissent-elles le lot ? (lots de ≥ 3 coquillages ; le lot 20 mélange 4 taxons)
    for spec in REFERENCES[:2] + [f"texture:{REGLAGE}-stats:tous"]:
        meta, X = charger_spec(L.a.cache, spec)
        L.run(spec, meta, X, "lot_label", "ind", role="data-juge",
              note="SONDE : prédire le LOT (pas un taxon) ; lots 4, 9, 11 mono-taxon, lot 20 = 4 taxons")


def exp_permutation(L: Lanceur):
    lignes = []
    for spec in REFERENCES[:2]:
        meta, X = par_coquillage(*charger_spec(L.a.cache, spec))  # par coquillage : 200 réévaluations rapides
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                r = permutation_labels(meta, X, L.ind, niveau, split, n_perm=L.a.n_perm, n_jobs=L.a.jobs)
                lignes.append({"features": spec, "niveau": niveau, "split": split, **r})
                print(lignes[-1], flush=True)
    sortie = Path("reports") / "permutation.csv"
    sortie.parent.mkdir(exist_ok=True)
    pd.DataFrame(lignes).round(4).to_csv(sortie, index=False)


def exp_zones(L: Lanceur):
    """Question 6 : que devient le score si on n'acquiert que k zones par coquillage (apprentissage et test) ?"""
    spec = REFERENCES[1]
    meta, X = charger_spec(L.a.cache, spec)
    zones = meta["nom_image"].map(zone).to_numpy()
    for k in (1, 2, 3, 5):
        for tirage in range(3):
            rng = np.random.default_rng(1000 * k + tirage)
            garde = np.zeros(len(meta), bool)
            for _, idx in meta.groupby("id_ind", sort=True).indices.items():
                dispo = sorted(set(zones[idx]))
                choisies = set(rng.choice(dispo, size=min(k, len(dispo)), replace=False).tolist())
                garde[idx] = np.isin(zones[idx], list(choisies))
            for niveau in ("classe", "ordre"):
                L.run(f"{spec}-k{k}-t{tirage}", meta[garde].reset_index(drop=True), X[garde], niveau, "lot", role="data-juge",
                      note=f"ROBUSTESSE : {k} zone(s) par coquillage tirée(s) au hasard (tirage {tirage}), apprentissage et test")


def exp_apprentissage(L: Lanceur):
    """Question 6 : le score monte-t-il encore avec le nombre de lots d'entraînement ? Le test (un lot dehors) ne change pas."""
    spec = REFERENCES[1]
    meta, X = charger_spec(L.a.cache, spec)
    for part in (0.25, 0.5, 0.75):
        for tirage in range(3):
            for niveau in ("classe", "ordre"):
                L.run(f"{spec}-lots{int(part * 100)}-t{tirage}", meta, X, niveau, "lot", role="data-juge",
                      note=f"APPRENTISSAGE : {int(part * 100)} % des lots d'entraînement de chaque pli, tirage {tirage}",
                      part_train=part, graine_train=100 * int(part * 100) + tirage)


def exp_banc(L: Lanceur):
    ext = L.a.extracteur
    for variante in L.a.variantes:
        for mode in L.a.modes:
            spec = f"{ext}:{L.a.reglage}-{variante}:{mode}"
            try:
                meta, X = charger_spec(L.a.cache, spec)
            except FileNotFoundError as e:
                print("cache absent :", e, flush=True)
                break
            for niveau in ("classe", "ordre"):
                for split in ("ind", "lot"):
                    L.run(spec, meta, X, niveau, split, note=L.a.note)


EXPS = {"fuite": exp_fuite, "niveaux": exp_niveaux, "classifieurs": exp_classifieurs, "agregation": exp_agregation,
        "sonde": exp_sonde, "permutation": exp_permutation, "banc": exp_banc, "zones": exp_zones, "apprentissage": exp_apprentissage}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--exp", nargs="+", choices=list(EXPS), required=True)
    p.add_argument("--extracteur", default="dinov2reg-b", help="pour --exp banc")
    p.add_argument("--variantes", nargs="+", default=["cls", "meanpatch", "mid-meanpatch"], help="pour --exp banc")
    p.add_argument("--reglage", default=REGLAGE, help="pour --exp banc, ex. tile224-r2-n16")
    p.add_argument("--modes", nargs="+", default=["200x200", "tous", "concat"], help="pour --exp banc")
    p.add_argument("--note", default="")
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--consigner", action="store_true")
    a = p.parse_args()
    L = Lanceur(a)
    for e in a.exp:
        print(f"== {e}", flush=True)
        EXPS[e](L)


if __name__ == "__main__":
    main()
