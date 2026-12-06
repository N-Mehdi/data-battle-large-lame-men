"""Protocole de réflectance réduit : indices recalculés sur un sous-ensemble d'angles (données synthétiques)."""

import numpy as np

from nacre.macro.protocole import CONTROLES, IRISEE, TERNES, indices_protocole, jeux_angles, resume


def _piece(irisee: bool, graine: int) -> np.ndarray:
    rng = np.random.default_rng(graine)
    R = np.full((10, 60, 80, 3), 0.002, np.float32)
    for k in range(10):
        teinte = np.array([1.0, 1.0, 1.0], np.float32)
        if irisee and 3 <= k <= 6:  # la couleur tourne entre 30 et 60°
            teinte = np.array([1.0 + 0.5 * np.sin(k), 1.0, 1.0 + 0.5 * np.cos(k)], np.float32)
        R[k, 15:45, 20:60] = 0.4 * teinte + rng.normal(0, 0.004, (30, 40, 3)).astype(np.float32)
    return R


def test_protocoles_reduits():
    ids = [IRISEE] + TERNES + CONTROLES
    R = {i: _piece(i == IRISEE or i == "20_6", g) for g, i in enumerate(ids)}
    angles = {i: [float(a) for a in range(0, 91, 10)] for i in ids}
    jeux = jeux_angles(angles[IRISEE])
    assert jeux["30 à 60°"] == [30.0, 40.0, 50.0, 60.0] and len([k for k in jeux if k.startswith("pas ")]) == 9
    tous = resume(indices_protocole(R, angles, jeux["0 à 90° (tous)"]))
    assert tous["rapport_separation"] > 3 and tous["controle_20_6"] == "forte" and tous["controle_20_3"] == "faible"
    utile = resume(indices_protocole(R, angles, jeux["30 à 60°"]))
    inutile = resume(indices_protocole(R, angles, jeux["0 et 90°"]))
    assert utile["rapport_separation"] > tous["rapport_separation"] > inutile["rapport_separation"]
