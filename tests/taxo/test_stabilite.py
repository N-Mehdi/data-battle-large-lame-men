"""Stabilité des réponses : données factices, aucun téléchargement."""

import numpy as np
import pandas as pd

from nacre.taxo.stabilite import empiler, stabilite


def test_stabilite_un_modele_par_lot_retire():
    rng = np.random.default_rng(0)
    lignes, X, inds = [], [], []
    for lot in range(6):
        classe = "A" if lot % 2 == 0 else "B"
        for k in range(2):
            inds.append(dict(id_ind=f"{lot}_{k}", lot=lot, classe=classe, ordre=f"o{lot % 3}", famille="f", genre="g"))
            for z in range(4):
                lignes.append(dict(id_ind=f"{lot}_{k}", nom_image=f"{lot}_{k}_{z}.tif"))
                X.append(rng.normal(0, 1, 8) + (3 if classe == "A" else -3) * (np.arange(8) < 2))
    meta, X, ind = pd.DataFrame(lignes), np.array(X, np.float32), pd.DataFrame(inds)
    meta_j = pd.DataFrame([dict(id_ind="j_1", nom_image=f"j{z}.tif") for z in range(3)] + [dict(id_ind="j_2", nom_image=f"k{z}.tif") for z in range(3)])
    X_j = np.vstack([rng.normal(0, 1, (3, 8)) + 3 * (np.arange(8) < 2), rng.normal(0, 1, (3, 8)) - 3 * (np.arange(8) < 2)]).astype(np.float32)
    d, resume = stabilite(meta, X, ind, meta_j, X_j, niveaux=("classe", "ordre"))
    assert set(d["lot_retire"]) == {"aucun", 0, 1, 2, 3, 4, 5}
    c = resume[resume["niveau"] == "classe"].set_index("id_ind")
    assert c.loc["j_1", "reponse"] == "A" and c.loc["j_2", "reponse"] == "B"
    assert (c["reponse_identique"] == 6).all() and (c["bascule"] == "").all()
    assert (resume["lots_retires"] == 6).all()


def test_empiler_met_les_blocs_les_uns_sous_les_autres():
    meta = pd.DataFrame(dict(id_ind=["a", "b"]))
    X = np.arange(12, dtype=np.float32).reshape(2, 6)
    m, E = empiler(meta, X, 2)
    assert list(m["id_ind"]) == ["a", "b"] * 3 and E.shape == (6, 2)
    assert (E[0] == [0, 1]).all() and (E[2] == [2, 3]).all() and (E[5] == [10, 11]).all()
