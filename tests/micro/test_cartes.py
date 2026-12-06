"""La carte est exacte : la moyenne des marges des patchs vaut la marge de la description moyenne."""

import numpy as np

from nacre.eval.juge import classifieur_defaut
from nacre.micro.cartes import marges, superposer


def test_marges_lineaires_binaire_et_multiclasse():
    rng = np.random.default_rng(0)
    for classes in (["A", "B"], ["A", "B", "C"]):
        X = rng.normal(size=(60, 8)).astype(np.float32)
        y = np.array(classes)[np.arange(60) % len(classes)]
        X[y == "A", 0] += 2.0
        pipe = classifieur_defaut().fit(X, y)
        jetons = rng.normal(size=(5, 16, 8)).astype(np.float32)  # 5 tuiles, 16 patchs
        par_patch = marges(jetons, pipe, "A", "B")
        assert par_patch.shape == (5, 16)
        assert np.isclose(par_patch.mean(), marges(jetons.mean(axis=(0, 1)), pipe, "A", "B"), atol=1e-4)
        # cohérent avec le classifieur : marge = écart des log-probabilités
        x = jetons.mean(axis=(0, 1))[None]
        lp = pipe.predict_log_proba(x)[0]
        ia, ib = list(pipe[-1].classes_).index("A"), list(pipe[-1].classes_).index("B")
        assert np.isclose(marges(x[0], pipe, "A", "B"), lp[ia] - lp[ib], atol=1e-3)


def test_superposer_milieu_neutre():
    img = np.full((140, 280, 3), 100, np.uint8)
    carte = np.zeros((11, 21), np.float32)
    carte[:, :10], carte[:, 10:] = 1.0, -1.0
    sans = superposer(img, np.zeros_like(carte), 1.0, "#257de0", "#f47230", largeur=140)
    avec = superposer(img, carte, 1.0, "#257de0", "#f47230", largeur=140)
    assert (sans == 100).all()  # marge nulle : image nue
    assert avec[30, 10, 2] > avec[30, 10, 0] and avec[30, 130, 0] > avec[30, 130, 2]  # bleu à gauche, orange à droite


def test_retrait_du_profil_de_position_garde_la_marge():
    from nacre.micro.cartes import assembler
    from nacre.micro.tuiles import Tuile

    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6)).astype(np.float32)
    y = np.array(["A", "B"])[np.arange(40) % 2]
    pipe = classifieur_defaut().fit(X, y)
    J = rng.normal(size=(3, 16, 6)).astype(np.float32) + np.linspace(0, 5, 16)[None, :, None]  # effet de position
    profil = J.mean(axis=0)
    M = marges(J - profil + profil.mean(axis=0), pipe, "A", "B")
    assert np.isclose(M.mean(), marges(J, pipe, "A", "B").mean(), atol=1e-4)
    tuiles = [Tuile(k, 0, 56 * k, np.zeros((56, 56, 3), np.uint8)) for k in range(3)]
    carte = assembler(tuiles, M, (56, 168))
    assert carte.shape == (5, 13) and np.isfinite(carte[:4, :12]).all() and np.isnan(carte[4]).all()
