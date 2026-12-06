"""Balayage du seuil d'apprentissage : combien de coquillages faut-il pour qu'un taxon soit appris ?

    PYTHONPATH=src python -m nacre.taxo.min_ind --racine …/dataset_etudiants --cache cache --consigner

La règle rendue : un taxon est appris à partir de 3 coquillages (`min_ind`). On la traite ici comme un hyperparamètre,
de 1 à 6, aux niveaux ordre, famille et genre, par lot et par coquillage, avec le juge commun.
Lecture sur une base fixe : les coquillages « de référence », évalués par lot avec le seuil 3. Pour chaque seuil, combien
sont lus juste, combien sont versés dans un taxon rare ajouté, combien ne sont plus évalués (taxon retiré).
Un taxon d'un seul lot, ou d'un seul coquillage, ne peut pas être vérifié hors de son lot : l'apprendre ne lui donne
aucun score, cela peut seulement déplacer les lectures des autres.
Sorties : lignes de memory/RESULTS.md (--consigner ; le seuil 3 est la référence déjà consignée), reports/min_ind.csv
(une ligne par seuil, niveau et découpage) et reports/min_ind_coquillages.csv. Règle de lecture : memory/DECISIONS.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import charger_tableau, table_individus
from nacre.eval.juge import consigner, etiquettes, evaluer

NIVEAUX_ESSAI = ("ordre", "famille", "genre")
SEUILS = (1, 2, 3, 4, 5, 6)
REFERENCE = 3


def main() -> None:
    from nacre.micro.experiences import charger_spec

    from .pipeline import SPEC

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--consigner", action="store_true")
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--sortie", type=Path, default=Path("reports/min_ind.csv"))
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0].assign(id_ind=lambda d: d["id_ind"].astype(str))
    meta, X = charger_spec(a.cache, a.spec)
    meta, X = meta.reset_index(drop=True), np.asarray(X)
    extracteur, reglage, mode = a.spec.split(":")
    lignes, tables = [], []
    for niveau in NIVEAUX_ESSAI:
        for split in ("lot", "ind"):
            res = {}
            for m in SEUILS:
                try:
                    res[m] = evaluer(meta, X, ind, niveau, split, min_ind=m, n_jobs=a.jobs)
                except ValueError as e:
                    print(f"{niveau}/{split}/seuil {m} : {e}", flush=True)
            ref = res[REFERENCE].preds
            base = ref[ref["evalue"]].set_index("id_ind")  # coquillages de référence : la même base pour tous les seuils
            appris_ref = set(res[REFERENCE].classes)
            for m, r in res.items():
                rid = ""
                if a.consigner and m != REFERENCE:
                    rid = consigner(r, "data-juge", "micro", f"{extracteur} {reglage} x{mode}",
                                    note=f"PISTE : seuil d'apprentissage à {m} coquillage(s) par taxon au lieu de 3 ; taxons appris : " + ", ".join(r.classes))
                pr = r.preds.set_index("id_ind").reindex(base.index)
                present = pr["predit"].notna()
                juste = present & (pr["predit"] == base["vrai"])
                verse = present & ~pr["predit"].isin(appris_ref)
                lab, ecartes = etiquettes(ind, niveau, m)
                lignes.append(dict(niveau=niveau, split=split, seuil=m, id=rid or ("référence" if m == REFERENCE else ""),
                                   n_taxons_appris=len(r.classes), taxons_appris=", ".join(r.classes), taxons_evalues=", ".join(r.classes_evaluees),
                                   n_ind=r.n_ind, bal_acc=round(r.bal_acc, 3), ic_bas=round(r.ic[0], 3), ic_haut=round(r.ic[1], 3), f1_macro=round(r.f1_macro, 3),
                                   n_reference=len(base), ref_justes=int(juste.sum()), ref_verses_taxon_rare=int(verse.sum()),
                                   ref_non_evalues=int((~present).sum()), confiance_ref=round(float(pr.loc[present, "proba_max"].mean()), 3),
                                   changes=" ; ".join(f"{i} ({base.loc[i, 'predit']} -> {pr.loc[i, 'predit']})" for i in base.index
                                                      if present[i] and pr.loc[i, "predit"] != base.loc[i, "predit"])))
                tables.append(r.preds.assign(seuil=m, split=split)[["seuil", "split", "niveau", "id_ind", "lot", "vrai", "predit", "proba_max", "evalue"]])
                print(f"{niveau}/{split} seuil {m} {rid} : {r.resume()} | référence {int(juste.sum())}/{len(base)} justes, "
                      f"{int(verse.sum())} versés, {int((~present).sum())} non évalués", flush=True)
    b = pd.DataFrame(lignes)
    b.to_csv(a.sortie, index=False)
    pd.concat(tables).to_csv(a.sortie.with_name(a.sortie.stem + "_coquillages.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(b.drop(columns=["taxons_appris", "taxons_evalues"]).to_string(index=False))
    print(f"BALAYAGE_ECRIT {a.sortie}")


if __name__ == "__main__":
    main()
