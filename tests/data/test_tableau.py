import pandas as pd
import pytest

from nacre.data import charger_tableau, controles, table_individus


def _ecrire(tmp_path, lignes):
    pd.DataFrame(lignes).to_csv(tmp_path / "dataset_nacre_train.csv", index=False)


def _ligne(lot, ind, dossier="micro", genre="Haliotis", nom="a.tif", **k):
    return dict(classe="Gasteropode", ordre="Lepetellida", famille="Haliotidae", genre=genre, espece="inconnu",
                lot=lot, individu=ind, piece="a", dossier=dossier, sous_dossier=f"lot{lot:02d}_ind{ind}", nom_image=nom,
                grossissement="200x500", **{"vitesse_obturation_(s)": "1/250", "angle_illumination": "", "ouverture": ""}) | k


def test_charger_et_individus(tmp_path):
    _ecrire(tmp_path, [_ligne(3, 1), _ligne(3, 1, nom="b.tif"), _ligne(20, 2, dossier="macro")])
    (tmp_path / "micro" / "lot03_ind1").mkdir(parents=True)
    (tmp_path / "micro" / "lot03_ind1" / "a.tif").write_bytes(b"x")
    (tmp_path / "micro" / "lot03_ind1" / "oubliee.tif").write_bytes(b"x")
    df = charger_tableau(tmp_path)
    assert df["id_ind"].tolist() == ["3_1", "3_1", "20_2"]
    assert df["chemin"][0] == "micro/lot03_ind1/a.tif" and df["espece"][0] == "Inconnu"
    assert df["vitesse_obturation_s"][0] == pytest.approx(0.004)
    ind = table_individus(df)
    assert ind[["id_ind", "n_micro", "n_macro"]].values.tolist() == [["3_1", 2, 0], ["20_2", 0, 1]]
    c = controles(df, tmp_path)
    assert c["n_images_listees_absentes"] == 2 and c["images_non_listees"] == ["micro/lot03_ind1/oubliee.tif"]


def test_labels_incoherents(tmp_path):
    _ecrire(tmp_path, [_ligne(3, 1), _ligne(3, 1, genre="Trochus", nom="b.tif")])
    with pytest.raises(ValueError):
        table_individus(charger_tableau(tmp_path))


def test_espece_en_binome(tmp_path):
    _ecrire(tmp_path, [_ligne(9, 1, genre="Pinctada", espece="margaritifera"),
                       _ligne(10, 1, genre="Margaritifera", espece="margaritifera")])
    df = charger_tableau(tmp_path)
    assert df["espece"].tolist() == ["Pinctada margaritifera", "Margaritifera margaritifera"]
    assert "espece_avec_plusieurs_genre" not in controles(df)
