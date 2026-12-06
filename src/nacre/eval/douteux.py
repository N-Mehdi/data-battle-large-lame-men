"""T11 / question 5 : étiquettes douteuses par « confident learning » (principe de cleanlab, Northcutt et al. 2021).

À partir des probabilités hors-pli déjà écrites par le juge (`reports/preds/R##.csv`, une ligne par coquillage) :
seuil d'un taxon = probabilité moyenne que le modèle lui donne sur les coquillages qui portent ce taxon ;
seuls les coquillages évalués par le juge sont examinés (par lot : taxons présents dans au moins deux lots) ;
un coquillage est « douteux » si un AUTRE taxon dépasse son propre seuil et l'emporte parmi ceux qui dépassent le leur.
Ce n'est pas une preuve d'erreur d'étiquette (les organisateurs jugent les étiquettes fiables) : c'est la liste des
coquillages que le modèle range ailleurs avec assurance. Sortie : reports/etiquettes_douteuses.csv.

    PYTHONPATH=src python -m nacre.eval.douteux
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Lignes de référence (mid-meanpatch, tous grossissements, logreg) : par coquillage puis par lot.
LIGNES = {"classe": ("R53", "R54"), "ordre": ("R55", "R56"), "famille": ("R74", "R75"), "genre": ("R76", "R77")}


def douteux(preds: pd.DataFrame) -> pd.DataFrame:
    classes = [c[2:] for c in preds.columns if c.startswith("p_")]
    # Seuls comptent les coquillages évalués par le juge : par lot, un taxon tenu dans un seul lot n'est jamais appris
    # quand son lot est retiré (probabilité nulle par construction), il n'a donc ni seuil ni verdict.
    connus = preds[preds["vrai"].isin(classes) & preds["evalue"].astype(str).str.lower().eq("true")]
    seuils = {k: float(connus.loc[connus["vrai"] == k, f"p_{k}"].mean()) for k in classes if (connus["vrai"] == k).any()}
    lignes = []
    for r in connus.itertuples():
        probas = {k: getattr(r, f"p_{k}") for k in classes}
        confiants = {k: v for k, v in probas.items() if k in seuils and v >= seuils[k]}
        confiant = max(confiants, key=confiants.get) if confiants else ""
        premier = max(probas, key=probas.get)
        if premier == r.vrai and confiant in ("", r.vrai):
            continue  # le modèle est d'accord avec l'étiquette
        lignes.append({"id_ind": r.id_ind, "lot": r.lot, "etiquette": r.vrai, "p_etiquette": probas[r.vrai],
                       "seuil_etiquette": round(seuils[r.vrai], 4), "taxon_prefere": premier, "p_taxon_prefere": probas[premier],
                       "seuil_taxon_prefere": round(seuils.get(premier, float("nan")), 4),
                       "verdict": "douteux : un autre taxon dépasse son seuil" if confiant not in ("", r.vrai)
                       else ("erreur du modèle sans assurance (sous le seuil du taxon préféré)" if premier in seuils
                             else "erreur du modèle vers un taxon sans seuil (présent dans un seul lot)")})
    return pd.DataFrame(lignes, columns=["id_ind", "lot", "etiquette", "p_etiquette", "seuil_etiquette", "taxon_prefere",
                                         "p_taxon_prefere", "seuil_taxon_prefere", "verdict"])


def main(depot: Path = Path(".")) -> pd.DataFrame:
    tout = []
    for niveau, (r_ind, r_lot) in LIGNES.items():
        for split, rid in (("ind", r_ind), ("lot", r_lot)):
            f = depot / "reports" / "preds" / f"{rid}.csv"
            if not f.exists():
                continue
            preds = pd.read_csv(f, dtype={"id_ind": str})
            preds.columns = [c.replace(" ", "_") for c in preds.columns]
            d = douteux(preds)
            d.insert(0, "niveau", niveau)
            d.insert(1, "split", split)
            d.insert(2, "ligne", rid)
            d["n_coquillages"] = len(preds)
            tout.append(d)
            print(f"{niveau} {split} ({rid}) : {int(d['verdict'].str.startswith('douteux').sum())} douteux, "
                  f"{int((~d['verdict'].str.startswith('douteux')).sum())} erreurs sans assurance, sur {len(preds)} coquillages", flush=True)
    res = pd.concat([d for d in tout if len(d)], ignore_index=True)
    res.to_csv(depot / "reports" / "etiquettes_douteuses.csv", index=False)
    return res


if __name__ == "__main__":
    print(main().to_string())
