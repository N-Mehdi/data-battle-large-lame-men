import numpy as np
import pandas as pd

from nacre.eval.conforme import hors_lot, quantile_conforme, resume, risque_couverture, scores


def test_quantile_conforme():
    s = np.arange(1, 10) / 10  # 9 scores : 0.1 ... 0.9
    assert quantile_conforme(s, 0.10) == 0.9  # rang ceil(10 * 0.9) = 9
    assert quantile_conforme(s, 0.20) == 0.8
    assert quantile_conforme(s[:8], 0.10) == float("inf")  # 8 unités ne suffisent pas pour 90 %
    assert quantile_conforme([], 0.5) == float("inf")


def _preds(n_lots=12, par_lot=3, graine=0):
    rng = np.random.default_rng(graine)
    lignes = []
    for lot in range(n_lots):
        for k in range(par_lot):
            vrai = "A" if lot % 2 else "B"
            p = float(np.clip(rng.normal(0.8, 0.15), 0.02, 0.98))
            pa, pb = (p, 1 - p) if vrai == "A" else (1 - p, p)
            lignes.append(dict(id_ind=f"{lot}_{k}", lot=lot, niveau="classe", vrai=vrai, predit="A" if pa > pb else "B",
                               proba_max=max(pa, pb), evalue=True, p_A=pa, p_B=pb))
    return pd.DataFrame(lignes)


def test_ensembles_hors_lot():
    d = _preds()
    assert np.allclose(scores(d), 1 - np.where(d["vrai"] == "A", d["p_A"], d["p_B"]))
    h = hors_lot(d, 0.10)
    assert len(h) == len(d) and (h["n_calibration"] == 33).all()
    r = resume(h)
    assert r["couverture"] >= 0.8 and 0 <= r["part_tranchee"] <= 1
    # alpha plus petit : ensembles plus grands, couverture au moins aussi bonne
    assert resume(hors_lot(d, 0.05))["taille_moyenne"] >= r["taille_moyenne"]
    # unité = lot : 11 lots de calibration
    assert (hors_lot(d, 0.10, "lot")["n_calibration"] == 11).all()


def test_risque_couverture():
    c = risque_couverture(_preds())
    assert c["part_gardee"].iloc[-1] == 1.0 and (c["risque"].between(0, 1)).all()
    assert c["seuil"].is_monotonic_decreasing
