"""Stabilité de la réponse au tirage des images : cas d'école (aucune donnée du challenge)."""

import numpy as np
import pandas as pd

from nacre.eval.images_necessaires import stabilite


def _coquillage(ident, lot, vrai, p_a):
    p_a = np.asarray(p_a, float)
    return pd.DataFrame(dict(id_ind=ident, lot=lot, vrai=vrai, p_A=p_a, p_B=1 - p_a))


def test_stabilite_cas_decole():
    net = _coquillage("1_1", 1, "A", [0.9] * 12)  # toutes les images d'accord
    partage = _coquillage("2_1", 2, "A", [0.9, 0.1] * 6 + [0.6])  # moitié pour, moitié contre : la réponse tient à une image
    s = stabilite(pd.concat([net, partage], ignore_index=True), tailles=(1, 3, 20), tirages=200, graine=0)
    assert set(s.n) == {1, 3}  # 20 images demandées : plus que le coquillage n'en a, ligne absente
    a = s[s.id_ind == "1_1"]
    assert (a.stabilite == 1.0).all() and a.juste.all() and (a.reponse == "A").all()
    b = s[s.id_ind == "2_1"].set_index("n").stabilite
    assert 0.3 < b[1] < 0.7 and b[3] < 0.9
    assert a.marge.iloc[0] > s[s.id_ind == "2_1"].marge.iloc[0]


def test_stabilite_reproductible():
    v = _coquillage("3_1", 3, "B", np.linspace(0.2, 0.8, 9))
    assert stabilite(v, tailles=(2,), tirages=50, graine=1).equals(stabilite(v, tailles=(2,), tirages=50, graine=1))
