"""Stabilité des réponses rendues : que répond le modèle sur le jeu du jury si l'on retire un lot d'entraînement ?

    PYTHONPATH=src python -m nacre.taxo.stabilite --train <...>/dataset_etudiants --cache-train <cache> --cache-jury <cache>/jury

Pour chaque lot étiqueté retiré à tour de rôle, le même modèle (standardisation + régression logistique par niveau) est
réappris sur les lots restants et appliqué aux coquillages du jury. Aucune étiquette du jury n'est lue, rien n'est réglé :
c'est une analyse de sensibilité des réponses déjà rendues, pas un score (rien ne va dans RESULTS).
Sorties : reports/stabilite_jury.csv (une ligne par lot retiré, coquillage et niveau) et reports/stabilite_jury_resume.csv.

Avec --augmente : même question pour un modèle appris aussi sur des copies assombries, floutées, etc. des images étiquetées
(caches `dinov2reg-b-<perturbation>` du jeu étiqueté), appliqué aux images d'origine du jury -> reports/stabilite_jury_augmente.csv.
Avec --nettete : modèle où l'on retire de la description ce que prédit la netteté de l'image -> reports/stabilite_jury_nettete.csv.
Avec --avis : un modèle par grossissement, pour voir s'ils sont d'accord sur chaque coquillage du jury -> reports/stabilite_jury_avis.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import charger_tableau, table_individus

from nacre.taxo.hierarchie import ModeleHierarchique
from nacre.taxo.pipeline import SPEC

NIVEAUX = ("classe", "ordre", "famille", "genre")


def stabilite(meta, X, ind, meta_j, X_j, niveaux=NIVEAUX) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = meta["id_ind"].astype(str).to_numpy()
    lot_de = dict(zip(ind["id_ind"].astype(str), ind["lot"]))
    lots_lignes = np.array([lot_de[i] for i in ids])
    lignes = []
    for retire in [None] + sorted(ind["lot"].unique()):
        m = np.ones(len(ids), bool) if retire is None else lots_lignes != retire
        sous = ind if retire is None else ind[ind["lot"] != retire]
        P = ModeleHierarchique(niveaux=list(niveaux)).fit(meta[m].reset_index(drop=True), X[m], sous).probas(meta_j, X_j)
        for niveau in niveaux:
            if niveau not in P:
                continue
            for i, p in P[niveau].iterrows():
                lignes.append(dict(lot_retire="aucun" if retire is None else int(retire), id_ind=i, niveau=niveau,
                                   taxon=p.idxmax(), proba=round(float(p.max()), 4), taxons_appris=len(p)))
    d = pd.DataFrame(lignes)
    plein = d[d["lot_retire"] == "aucun"].set_index(["id_ind", "niveau"])
    resume = []
    for (i, niveau), g in d[d["lot_retire"] != "aucun"].groupby(["id_ind", "niveau"], sort=False):
        ref = plein.loc[(i, niveau)]
        meme = g["taxon"] == ref["taxon"]
        autres = g[~meme]
        resume.append(dict(id_ind=i, niveau=niveau, reponse=ref["taxon"], proba=ref["proba"], lots_retires=len(g),
                           reponse_identique=int(meme.sum()), proba_min=round(float(g[meme]["proba"].min()), 4) if meme.any() else np.nan,
                           bascule=" ; ".join(f"sans le lot {r.lot_retire} : {r.taxon} ({r.proba:.2f})" for r in autres.itertuples())))
    return d, pd.DataFrame(resume)


def empiler(meta: pd.DataFrame, X: np.ndarray, d: int) -> tuple[pd.DataFrame, np.ndarray]:
    """X = [origine | copie 1 | ...] par blocs de d colonnes -> les blocs les uns sous les autres, meta répété."""
    n = X.shape[1] // d
    return pd.concat([meta] * n, ignore_index=True), np.concatenate([X[:, k * d : (k + 1) * d] for k in range(n)])


def augmente(cache_train: Path, spec: str, ind, meta_j, X_j, niveaux=NIVEAUX) -> pd.DataFrame:
    from nacre.micro.experiences import charger_spec
    from nacre.micro.fusion import aligner
    from nacre.micro.pistes import PERTURBATIONS

    extracteur, variante, mode = spec.split(":")
    propre = charger_spec(cache_train, spec)
    lignes = []
    for nom, perts in (("référence", ()), ("copies sombres et floues", ("sombre", "flou")), ("quatre perturbations", tuple(PERTURBATIONS))):
        meta, X, tailles = aligner([propre] + [charger_spec(cache_train, f"{extracteur}-{q}:{variante}:{mode}") for q in perts])
        metas, Xs = empiler(meta, X, tailles[0])
        P = ModeleHierarchique(niveaux=list(niveaux)).fit(metas, Xs, ind).probas(meta_j, X_j)
        for niveau, pr in P.items():
            for i, p in pr.iterrows():
                lignes.append(dict(modele=nom, id_ind=i, niveau=niveau, taxon=p.idxmax(), proba=round(float(p.max()), 4),
                                   second=p.drop(p.idxmax()).idxmax(), proba_second=round(float(p.drop(p.idxmax()).max()), 4)))
    return pd.DataFrame(lignes)


def nettete(cache_train: Path, cache_jury: Path, spec: str, ind, niveaux=NIVEAUX) -> pd.DataFrame:
    """Réponses sur le jeu du jury quand on retire de la description ce que prédit la netteté de l'image (ou toute la
    prise de vue) : `nacre.micro.pistes.SansPriseDeVue`, régression ajustée sur le jeu étiqueté seulement."""
    from functools import partial

    from nacre.micro.experiences import REGLAGE, charger_spec
    from nacre.micro.fusion import aligner
    from nacre.micro.pistes import GROUPES_STATS, SansPriseDeVue

    stats = f"texture:{REGLAGE}-stats:tous"
    meta, X, tailles = aligner([charger_spec(cache_train, spec), charger_spec(cache_train, stats)])
    meta_j, X_j, _ = aligner([charger_spec(cache_jury, spec), charger_spec(cache_jury, stats)])
    lignes = []
    for nom, cols in (("référence", ()), ("netteté neutralisée", GROUPES_STATS["netteté"]), ("prise de vue neutralisée", None)):
        P = ModeleHierarchique(niveaux=list(niveaux), classifieur=partial(SansPriseDeVue, tailles[0], False, cols)).fit(meta, X, ind).probas(meta_j, X_j)
        for niveau, pr in P.items():
            for i, p in pr.iterrows():
                lignes.append(dict(modele=nom, id_ind=i, niveau=niveau, taxon=p.idxmax(), proba=round(float(p.max()), 4),
                                   second=p.drop(p.idxmax()).idxmax(), proba_second=round(float(p.drop(p.idxmax()).max()), 4)))
    return pd.DataFrame(lignes)


def avis(cache_train: Path, cache_jury: Path, spec: str, ind, niveaux=("classe", "ordre")) -> pd.DataFrame:
    """Trois grossissements, trois avis, sur le jeu du jury : un modèle par grossissement (et le modèle « tous »), appris
    sur les 27 coquillages étiquetés. Contrôle descriptif des réponses rendues : aucun score, rien n'est réglé là-dessus."""
    from nacre.micro.experiences import charger_spec

    extracteur, variante, _ = spec.split(":")
    lignes = []
    for mode in ("200x200", "200x500", "200x1500", "tous"):
        meta, X = charger_spec(cache_train, f"{extracteur}:{variante}:{mode}")
        meta_j, X_j = charger_spec(cache_jury, f"{extracteur}:{variante}:{mode}")
        P = ModeleHierarchique(niveaux=list(niveaux)).fit(meta, X, ind).probas(meta_j, X_j)
        for niveau, pr in P.items():
            for i, p in pr.iterrows():
                lignes.append(dict(modele=mode, id_ind=i, niveau=niveau, taxon=p.idxmax(), proba=round(float(p.max()), 4),
                                   second=p.drop(p.idxmax()).idxmax(), proba_second=round(float(p.drop(p.idxmax()).max()), 4)))
    return pd.DataFrame(lignes)


def main() -> None:
    from nacre.micro.experiences import charger_spec

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--cache-train", type=Path, required=True)
    p.add_argument("--cache-jury", type=Path, required=True)
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--sortie", type=Path, default=Path("reports/stabilite_jury.csv"))
    p.add_argument("--augmente", action="store_true", help="modèle appris aussi sur des copies perturbées, au lieu des lots retirés")
    p.add_argument("--nettete", action="store_true", help="modèle où la part de la description prédite par la netteté est retirée")
    p.add_argument("--avis", action="store_true", help="un modèle par grossissement : sont-ils d'accord sur les coquillages du jury ?")
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.train))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache_train, a.spec)
    meta_j, X_j = charger_spec(a.cache_jury, a.spec)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    if a.augmente or a.nettete or a.avis:
        d = (avis(a.cache_train, a.cache_jury, a.spec, ind) if a.avis else
             nettete(a.cache_train, a.cache_jury, a.spec, ind) if a.nettete else augmente(a.cache_train, a.spec, ind, meta_j, X_j))
        f = a.sortie.with_name(a.sortie.stem + ("_avis.csv" if a.avis else "_nettete.csv" if a.nettete else "_augmente.csv"))
        d.to_csv(f, index=False)
        print(d.pivot_table(index=["niveau", "id_ind"], columns="modele", values="taxon", aggfunc="first", sort=False).to_string())
        print(d.pivot_table(index=["niveau", "id_ind"], columns="modele", values="proba", aggfunc="first", sort=False).to_string())
        print(f"AUGMENTE_OK {len(d)} lignes, {f}")
        return
    d, resume = stabilite(meta, X, ind, meta_j, X_j)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.sortie, index=False)
    resume.to_csv(a.sortie.with_name(a.sortie.stem + "_resume.csv"), index=False)
    print(resume.to_string(index=False))
    print(f"STABILITE_OK {len(d)} lignes, {a.sortie}")


if __name__ == "__main__":
    main()
