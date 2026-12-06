import numpy as np
import pandas as pd

from nacre.micro.fusion import FusionTardive, aligner


def test_fusion_tardive_et_alignement():
    rng = np.random.default_rng(0)
    y = np.array(["A", "B", "C"])[np.arange(90) % 3]
    X = rng.normal(size=(90, 10)).astype(np.float32)
    X[y == "A", 0] += 3
    X[y == "B", 7] += 3
    f = FusionTardive([4, 6]).fit(X, y)
    p = f.predict_proba(X)
    assert p.shape == (90, 3) and np.allclose(p.sum(axis=1), 1) and (f.predict(X) == y).mean() > 0.8
    m1 = pd.DataFrame({"id_ind": ["1_1", "1_1", "2_1"], "piece": "a", "nom_image": ["a", "b", "c"]})
    m2 = m1.iloc[[2, 0]].reset_index(drop=True)  # ordre différent, une image en moins
    meta, Xc, tailles = aligner([(m1, np.arange(6).reshape(3, 2)), (m2, np.array([[30], [10]]))])
    assert list(meta["nom_image"]) == ["a", "c"] and tailles == [2, 1]
    assert Xc.tolist() == [[0, 1, 10], [4, 5, 30]]
