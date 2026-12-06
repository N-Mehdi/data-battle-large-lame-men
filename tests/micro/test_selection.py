import numpy as np
import pandas as pd

from nacre.eval import evaluer
from nacre.micro.selection import ChoixGrossissement, Descendant, SansAux, avec_aux


def _jeu(graine=0):
    """12 coquillages, 6 lots, 2 classes x 2 ordres ; le signal de classe n'existe qu'au premier grossissement."""
    rng = np.random.default_rng(graine)
    lignes, X = [], []
    for k in range(12):
        lot, ordre = k // 2, ["A1", "A2", "B1", "B2"][k % 4]
        for g in ("200x200", "200x500", "200x1500"):
            for _ in range(4):
                x = rng.normal(size=6)
                if g == "200x200":
                    x[0] += 4 if ordre[0] == "A" else -4
                else:
                    x[0] += rng.normal(scale=4)
                x[1] += 3 if ordre[1] == "1" else -3
                lignes.append(dict(id_ind=f"{lot}_{k}", grossissement=g))
                X.append(x)
    meta = pd.DataFrame(lignes)
    ind = meta.drop_duplicates("id_ind")[["id_ind"]].assign(
        lot=lambda d: d["id_ind"].str.split("_").str[0].astype(int),
        ordre=lambda d: [["A1", "A2", "B1", "B2"][int(i.split("_")[1]) % 4] for i in d["id_ind"]])
    ind["classe"] = ind["ordre"].str[0]
    return meta, np.array(X, np.float32), ind


def test_choix_grossissement_et_descendant(tmp_path):
    meta, X, ind = _jeu()
    Xa = avec_aux(meta, X, dict(zip(ind["id_ind"], ind["lot"])))
    assert Xa.shape[1] == X.shape[1] + 3
    y = ind.set_index("id_ind")["classe"].reindex(meta["id_ind"]).to_numpy()
    c = ChoixGrossissement(journal=str(tmp_path / "j.jsonl"), etiquette="essai").fit(Xa, y)
    assert c.choix_ == (0,) and (tmp_path / "j.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert ChoixGrossissement(critere="proba", options=("tous", (0,), (1,), (2,), (0, 1))).fit(Xa, y).choix_ == (0,)
    P = c.predict_proba(Xa)
    assert np.allclose(P.sum(axis=1), 1)
    # toutes les lignes d'un coquillage reçoivent la même probabilité (moyenne de ses images utiles)
    assert all(np.allclose(P[(meta["id_ind"] == i).to_numpy()], P[(meta["id_ind"] == i).to_numpy()][0]) for i in ind["id_ind"])
    res = evaluer(meta, Xa, ind, "classe", "lot", classifieur=ChoixGrossissement, min_ind=3, n_boot=0)
    assert res.bal_acc == 1.0

    carte = dict(zip(ind["ordre"], ind["classe"]))
    yo = ind.set_index("id_ind")["ordre"].reindex(meta["id_ind"]).to_numpy()
    d = Descendant(carte, ChoixGrossissement, SansAux).fit(Xa, yo)
    Pd = d.predict_proba(Xa)
    assert Pd.shape == (len(Xa), 4) and np.allclose(Pd.sum(axis=1), 1)
    assert (d.predict(Xa) == yo).mean() > 0.9
    res = evaluer(meta, Xa, ind, "ordre", "lot", classifieur=lambda: Descendant(carte, SansAux, SansAux), min_ind=3, n_boot=0)
    assert res.bal_acc > 0.7
