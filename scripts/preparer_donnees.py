"""Prépare le jeu d'apprentissage à 28 coquillages : ajoute au tableau les images micro de 20_3.

    python scripts/preparer_donnees.py <dossier dataset_etudiants> <dossier de sortie>

Le tableau fourni ne liste que les images macro du coquillage 20_3 ; ses 15 images micro ont été envoyées à part.
Ce script ne modifie pas le dossier d'origine : il crée un dossier de sortie avec des liens vers `micro/` et `macro/`
et un tableau complété (taxonomie de 20_3 reprise de ses lignes macro). Sans effet si les lignes existent déjà.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pandas as pd

LOT, INDIVIDU, SOUS_DOSSIER = "20", "3", "lot20_ind3"


def main() -> None:
    source, sortie = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    tableau = next(p for p in sorted(source.glob("*.csv")) if "dictionnaire" not in p.name)
    df = pd.read_csv(tableau, dtype=str, keep_default_na=False)
    coq = df[(df["lot"] == LOT) & (df["individu"] == INDIVIDU)]
    images = sorted(p.name for p in (source / "micro" / SOUS_DOSSIER).glob("*.tif"))
    if coq.empty or not images:
        raise SystemExit("Coquillage 20_3 introuvable dans le tableau, ou dossier micro/lot20_ind3 absent.")
    if (coq["dossier"].str.lower() == "micro").any():
        print("Le tableau contient déjà les images micro de 20_3 : rien à ajouter.")
    else:
        modele = coq.iloc[0]
        lignes = []
        for nom in images:
            ligne = {c: "" for c in df.columns}
            ligne.update({c: modele[c] for c in ("classe", "ordre", "famille", "genre", "espece", "lot", "individu", "piece")})
            g = re.search(r"200x\d+", nom)
            ligne.update(dossier="micro", sous_dossier=SOUS_DOSSIER, nom_image=nom, grossissement=g.group(0) if g else "")
            lignes.append(ligne)
        df = pd.concat([df, pd.DataFrame(lignes)[df.columns]], ignore_index=True)
        print(f"{len(lignes)} images micro de 20_3 ajoutées au tableau.")
    sortie.mkdir(parents=True, exist_ok=True)
    for d in ("micro", "macro"):
        lien = sortie / d
        if not lien.exists():
            lien.symlink_to(source / d, target_is_directory=True)
    if (source / "dictionnaire.csv").exists():
        shutil.copy2(source / "dictionnaire.csv", sortie / "dictionnaire.csv")
    df.to_csv(sortie / tableau.name, index=False)
    ids = (df["lot"] + "_" + df["individu"])[df["dossier"].str.lower() == "micro"].nunique()
    print(f"Tableau écrit : {sortie / tableau.name} ({len(df)} lignes, {ids} coquillages avec images micro)")


if __name__ == "__main__":
    main()
