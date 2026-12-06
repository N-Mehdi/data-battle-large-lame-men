"""`nacre.macro.iridescence.iridescences` : un jeu sans macro exploitable ne doit rien rendre, sans erreur."""

import pandas as pd

from nacre.macro.iridescence import iridescences


def test_dossier_sans_tableau(tmp_path):
    (tmp_path / "micro" / "a").mkdir(parents=True)
    assert iridescences(tmp_path, tmp_path / "cache") == ({}, [])


def test_tableau_sans_macro(tmp_path):
    pd.DataFrame([dict(lot=1, individu=1, piece="a", dossier="micro", sous_dossier="lot01_ind1", nom_image="x.tif",
                       grossissement="200x200")]).to_csv(tmp_path / "jeu.csv", index=False)
    indices, illisibles = iridescences(tmp_path, tmp_path / "cache")
    assert indices == {} and illisibles == []
