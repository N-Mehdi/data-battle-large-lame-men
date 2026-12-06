"""Tests du juge sur données synthétiques. Lancer : PYTHONPATH=src python -m pytest tests -q"""

import numpy as np
import pandas as pd
import pytest

from nacre.eval import comparer, consigner, etiquettes, evaluer, permutation_labels


def _jeu(signal=3.0, graine=0, effet_lot=0.0):
    """30 coquillages, 6 lots, 2 classes + 1 taxon rare ; 10 images par coquillage."""
    rng = np.random.default_rng(graine)
    lignes, X, ind = [], [], []
    for k in range(30):
        lot, individu = k // 5 + 1, k % 5 + 1
        classe = "A" if k % 2 == 0 else "B"
        ordre = {0: "o1", 1: "o2"}[k % 2] if k < 28 else "rare"
        ind.append(dict(id_ind=f"{lot}_{individu}", lot=lot, individu=individu, classe=classe, ordre=ordre))
        centre = np.zeros(8)
        centre[0] = signal if classe == "A" else -signal
        centre[1:] = rng.normal(0, 1, 7) * 2 + effet_lot * lot  # signature propre au coquillage
        for i in range(10):
            lignes.append(dict(id_ind=f"{lot}_{individu}", nom_image=f"{k}_{i}.tif"))
            X.append(centre + rng.normal(0, 1, 8))
    return pd.DataFrame(lignes), np.array(X), pd.DataFrame(ind)


def test_etiquettes_ecarte_rares_et_inconnus():
    _, _, ind = _jeu()
    ind.loc[0, "ordre"] = "Inconnu"
    lab, ecartes = etiquettes(ind, "ordre")
    assert "rare" not in set(lab) and ecartes["taxons_rares"] == {"rare": 2} and ecartes["inconnus"] == ["1_1"]


@pytest.mark.parametrize("split", ["ind", "lot"])
def test_signal_retrouve(split):
    meta, X, ind = _jeu()
    res = evaluer(meta, X, ind, "classe", split, n_boot=200)
    assert res.n_ind == 30 and res.bal_acc > 0.9 and res.ic[0] <= res.bal_acc <= res.ic[1]
    assert set(res.preds.columns) >= {"id_ind", "niveau", "vrai", "predit", "proba_max", "evalue"}
    assert len(res.preds) == 30 and res.hasard == 0.5


def test_sans_signal_proche_du_hasard_et_fuite_par_image():
    from sklearn.neighbors import KNeighborsClassifier

    meta, X, ind = _jeu(signal=0.0)
    voisin = lambda: KNeighborsClassifier(1)  # retrouve l'image sœur du même coquillage
    honnete = evaluer(meta, X, ind, "classe", "ind", classifieur=voisin, n_boot=0)
    fuite = evaluer(meta, X, ind, "classe", "image", classifieur=voisin, n_boot=0)
    assert honnete.bal_acc < 0.75
    assert fuite.bal_acc > max(0.8, honnete.bal_acc + 0.15)  # la signature du coquillage fuit entre ses images
    assert len(fuite.preds) == len(meta)


def test_taxon_mono_lot_non_compte():
    meta, X, ind = _jeu()
    ind["ordre"] = ind["classe"].map({"A": "o1", "B": "o2"})
    ind.loc[ind["lot"] == 6, "ordre"] = "o3"  # o3 n'existe que dans le lot 6
    res = evaluer(meta, X, ind, "ordre", "lot", n_boot=0)
    assert res.classes_evaluees == ["o1", "o2"] and res.n_ind == 25 and res.remarques
    assert not res.preds.loc[res.preds["vrai"] == "o3", "evalue"].any()


def test_permutation_comparer_consigner(tmp_path):
    meta, X, ind = _jeu()
    perm = permutation_labels(meta, X, ind, "classe", n_perm=10)
    assert perm["observe"] > perm["moyenne_permutation"] and perm["p"] <= 0.1
    a = evaluer(meta, X, ind, "classe", n_boot=0)
    b = evaluer(meta, X[:, 1:], ind, "classe", n_boot=0)  # sans la colonne qui porte le signal
    d = comparer(a.preds, b.preds, n_boot=100)
    assert d["difference"] < 0 and d["n_ind"] == 30
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "RESULTS.md").write_text("# R\n\n| id | quand |\n| --- | --- |\n", encoding="utf-8")
    assert consigner(a, "micro", "micro", "synthetique", depot=tmp_path) == "R01"
    assert consigner(b, "micro", "micro", "synthetique", depot=tmp_path) == "R02"
    assert (tmp_path / "reports" / "preds" / "R02.csv").exists()
    assert (tmp_path / "memory" / "RESULTS.md").read_text(encoding="utf-8").count("\n| R") == 2


def test_classifieurs_compares():
    from nacre.eval.classifieurs import CLASSIFIEURS

    meta, X, ind = _jeu()
    for nom, fabrique in CLASSIFIEURS.items():
        res = evaluer(meta, X, ind, "classe", "lot", classifieur=fabrique, n_boot=0)
        assert res.bal_acc > 0.85, nom


def test_part_train_reduit_l_entrainement_pas_le_test():
    meta, X, ind = _jeu()
    plein = evaluer(meta, X, ind, "classe", "lot", n_boot=0)
    reduit = evaluer(meta, X, ind, "classe", "lot", n_boot=0, part_train=0.4, graine_train=1)
    assert list(reduit.preds["id_ind"]) == list(plein.preds["id_ind"]) and reduit.n_ind == plein.n_ind
    assert any("entraînement réduit à 40%" in r for r in reduit.remarques)
    assert reduit.bal_acc > 0.8  # le signal est fort : deux lots suffisent
    assert not np.allclose(reduit.preds["proba_max"], plein.preds["proba_max"])
