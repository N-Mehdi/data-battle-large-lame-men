"""Pipeline final : lecture d'un dossier d'images sans tableau, réglages lus dans la spec, ensembles conformes."""

import numpy as np
import pandas as pd
import pytest
import tifffile

from nacre.taxo.pipeline import ensembles, lire_reglage, lister_dossier


def test_lire_reglage():
    r = lire_reglage("dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous")
    assert r == dict(extracteur="dinov2reg-b", taille=224, reduction=1, max_tuiles=16, sortie="mid-meanpatch", mode="tous")


def test_lister_dossier(tmp_path):
    for sous, nom in [("A", "z1_200x200.tif"), ("A", "z1_200x500.tif"), ("B", "photo.tiff")]:
        (tmp_path / sous).mkdir(exist_ok=True)
        tifffile.imwrite(tmp_path / sous / nom, np.zeros((8, 8, 3), np.uint8))
    d = lister_dossier(tmp_path)
    assert list(d["id_ind"]) == ["A", "A", "B"]
    assert list(d["grossissement"]) == ["200x200", "200x500", "inconnu"]
    assert {"nom_image", "lot", "individu", "id_ind", "piece", "grossissement", "chemin"} <= set(d.columns)
    with pytest.raises(FileNotFoundError):
        lister_dossier(tmp_path / "A" / "rien")


def test_ensembles():
    probas = pd.DataFrame(dict(id_ind=["x"] * 3 + ["y"] * 3, niveau="ordre", taxon=["a", "b", "c"] * 2,
                               proba=[0.90, 0.07, 0.03, 0.45, 0.40, 0.15]))
    cal = {"ordre": dict(scores=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])}  # 9 scores : quantile à 90 % = le plus grand
    e = ensembles(probas, cal, 0.10).set_index("id_ind")
    assert e.loc["x", "ensemble"] == "a (0.90)" and e.loc["x", "taille"] == 1  # seuil p >= 0,2
    assert e.loc["y", "taille"] == 2 and e.loc["y", "n_taxons"] == 3
    # trop peu de scores pour 95 % : tout est gardé (non calibrable)
    assert (ensembles(probas, cal, 0.05)["taille"] == 3).all()
