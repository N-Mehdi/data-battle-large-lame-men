"""Essai « classe taxon_rare » : regrouper les taxons de moins de 3 coquillages sous une étiquette apprise.

    PYTHONPATH=src python -m nacre.taxo.rare_classe --racine …/dataset_etudiants --cache cache --consigner

À chaque niveau (ordre, famille, genre), les taxons trop rares pour être appris sont réunis sous « taxon_rare », apprise
comme une classe de plus par le même classifieur. Deux questions, lues par lot et par coquillage :
- pertinence : les coquillages rares sont-ils reconnus comme tels (rappel de « taxon_rare ») ?
- fragilité : les coquillages des taxons de référence sont-ils moins bien lus qu'avant (juste -> faux, versés à tort) ?
La référence (même juge, sans la classe) est recalculée dans le même passage, pour comparer coquillage par coquillage.
Sorties : lignes de memory/RESULTS.md (avec --consigner), reports/rare_classe.csv (une ligne par coquillage) et
reports/rare_classe_bilan.csv. Règle de lecture : memory/DECISIONS.md, écrite avant.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import INCONNU, charger_tableau, table_individus
from nacre.eval.juge import bal_acc, consigner, etiquettes, evaluer

RARE = "taxon_rare"
NIVEAUX_ESSAI = ("ordre", "famille", "genre")


def regrouper(ind: pd.DataFrame, niveau: str, min_ind: int = 3) -> tuple[pd.DataFrame, dict]:
    """Tableau des coquillages où les taxons de moins de `min_ind` coquillages portent l'étiquette RARE."""
    _, ecartes = etiquettes(ind, niveau, min_ind)
    rares = ecartes["taxons_rares"]
    out = ind.copy()
    out[niveau] = out[niveau].astype(str).where(~out[niveau].astype(str).isin(rares), RARE)
    return out, rares


def comparer(ref: pd.DataFrame, avec: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Prédictions appariées par coquillage (référence, puis avec la classe) et chiffres de lecture."""
    r = ref[ref["evalue"]].set_index("id_ind")
    a = avec.set_index("id_ind")
    t = a[["lot", "vrai", "predit", "proba_max", "evalue"]].rename(columns={"predit": "predit_avec", "proba_max": "proba_avec"})
    t["predit_ref"] = r["predit"].reindex(t.index)
    t["proba_ref"] = r["proba_max"].reindex(t.index)
    c = t[t["predit_ref"].notna()]  # coquillages des taxons de référence, évalués dans les deux passages
    rare = t[(t["vrai"] == RARE) & t["evalue"]]
    classes = sorted(c["vrai"].unique())
    chiffres = dict(
        n_reference=len(c), justes_ref=int((c["predit_ref"] == c["vrai"]).sum()), justes_avec=int((c["predit_avec"] == c["vrai"]).sum()),
        perdus=int(((c["predit_ref"] == c["vrai"]) & (c["predit_avec"] != c["vrai"])).sum()),
        gagnes=int(((c["predit_ref"] != c["vrai"]) & (c["predit_avec"] == c["vrai"])).sum()),
        verses_a_tort=int((c["predit_avec"] == RARE).sum()),
        bal_acc_ref=round(bal_acc(c["vrai"], c["predit_ref"], classes), 3), bal_acc_avec=round(bal_acc(c["vrai"], c["predit_avec"], classes), 3),
        confiance_ref=round(float(c["proba_ref"].mean()), 3), confiance_avec=round(float(c["proba_avec"].mean()), 3),
        n_rares=len(rare), rares_reconnus=int((rare["predit_avec"] == RARE).sum()),
        rappel_rare=round(float((rare["predit_avec"] == RARE).mean()), 3) if len(rare) else float("nan"),
        rares_lus=" ; ".join(f"{i} -> {p}" for i, p in rare["predit_avec"].items()),
        perdus_lesquels=" ; ".join(f"{i} ({v} -> {p})" for i, (v, p, pr) in c[["vrai", "predit_avec", "predit_ref"]].iterrows() if pr == v and p != v))
    return t.reset_index(), chiffres


def main() -> None:
    from nacre.micro.experiences import charger_spec

    from .pipeline import SPEC

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default=SPEC)
    p.add_argument("--consigner", action="store_true")
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--sortie", type=Path, default=Path("reports/rare_classe.csv"))
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0].assign(id_ind=lambda d: d["id_ind"].astype(str))
    meta, X = charger_spec(a.cache, a.spec)
    meta, X = meta.reset_index(drop=True), np.asarray(X)
    extracteur, reglage, mode = a.spec.split(":")
    tables, lignes = [], []
    for niveau in NIVEAUX_ESSAI:
        ind_r, rares = regrouper(ind, niveau)
        n_rares = int(sum(rares.values()))
        print(f"{niveau} : taxons regroupés {rares} ({n_rares} coquillages)", flush=True)
        if n_rares < 3:
            print(f"{niveau} : moins de 3 coquillages rares, classe non apprise", flush=True)
            continue
        for split in ("lot", "ind"):
            ref = evaluer(meta, X, ind, niveau, split, n_boot=0, n_jobs=a.jobs)
            try:
                res = evaluer(meta, X, ind_r, niveau, split, n_jobs=a.jobs)
            except ValueError as e:
                print(f"{niveau}/{split} : {e}", flush=True)
                continue
            rid = ""
            if a.consigner:
                rid = consigner(res, "data-juge", "micro", f"{extracteur} {reglage} x{mode}",
                                note="PISTE : classe taxon_rare, taxons de moins de 3 coquillages regroupés (" + ", ".join(sorted(rares)) + ")")
            t, c = comparer(ref.preds, res.preds)
            tables.append(t.assign(niveau=niveau, split=split))
            lignes.append(dict(niveau=niveau, split=split, id=rid, bal_acc=round(res.bal_acc, 3), ic_bas=round(res.ic[0], 3), ic_haut=round(res.ic[1], 3),
                               n_ind=res.n_ind, classes=", ".join(res.classes_evaluees), **c))
            print(f"{rid} {res.resume()} | référence : {c['justes_ref']}/{c['n_reference']} justes -> {c['justes_avec']} ; perdus {c['perdus']}, "
                  f"versés à tort {c['verses_a_tort']} ; rares reconnus {c['rares_reconnus']}/{c['n_rares']}", flush=True)
    pd.concat(tables).to_csv(a.sortie, index=False)
    b = pd.DataFrame(lignes)
    b.to_csv(a.sortie.with_name(a.sortie.stem + "_bilan.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(b.to_string(index=False))
    print(f"ESSAI_ECRIT {a.sortie}")


if __name__ == "__main__":
    main()
