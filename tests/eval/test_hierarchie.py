import numpy as np
import pandas as pd

from nacre.taxo import ModeleHierarchique, nouveaute


def _jeu(graine=0):
    rng = np.random.default_rng(graine)
    taxons = [("A", "a1"), ("A", "a2"), ("B", "b1"), ("B", "b2")]
    ind, lig, X = [], [], []
    for k in range(24):
        cl, o = taxons[k % 4]
        ind.append(dict(id_ind=f"{k // 4}_{k % 4}", lot=k // 4, classe=cl, ordre=o, famille="Inconnu"))
        centre = np.zeros(6)
        centre[0] = 4 if cl == "A" else -4
        centre[1] = 4 if o.endswith("1") else -4
        for _ in range(6):
            lig.append(dict(id_ind=ind[-1]["id_ind"]))
            X.append(centre + rng.normal(0, 1, 6))
    return pd.DataFrame(lig), np.array(X), pd.DataFrame(ind)


def test_chemin_et_arret():
    meta, X, ind = _jeu()
    m = ModeleHierarchique(niveaux=["classe", "ordre", "famille"], seuils={"ordre": 0.6}).fit(meta, X, ind)
    assert set(m.modeles_) == {"classe", "ordre"}  # famille : tout Inconnu, non proposée
    pred = m.predict(meta, X).set_index("id_ind")
    vrai = ind.set_index("id_ind")
    assert (pred["classe"] == vrai["classe"]).all() and (pred["ordre"] == vrai["ordre"]).mean() > 0.9
    assert pred.loc["0_0", "reponse"] == "A > a1" and pred.loc["0_0", "famille_decision"] == "non proposé"
    # Un coquillage ambigu sur l'ordre : on s'arrête à la classe.
    amb = pd.DataFrame({"id_ind": ["x"] * 4})
    Xa = np.tile([4.0, 0.0, 0, 0, 0, 0], (4, 1))
    r = m.predict(amb, Xa).iloc[0]
    assert r["classe_decision"] == "retenu" and r["ordre_decision"] == "incertain" and r["reponse"] == "A"


def test_nouveaute():
    meta, X, ind = _jeu()
    proche = pd.DataFrame({"id_ind": ["p"] * 5}), X[:5] + 0.01
    loin = pd.DataFrame({"id_ind": ["l"] * 5}), np.tile([0.0, 0, 30, -30, 30, -30], (5, 1))
    a = nouveaute(meta, X, ind, *proche).iloc[0]
    b = nouveaute(meta, X, ind, *loin).iloc[0]
    assert a["sim_plus_proche"] > b["sim_plus_proche"] and b["rang_nouveaute"] <= a["rang_nouveaute"]
    assert a["plus_proches"].startswith("0_0")
