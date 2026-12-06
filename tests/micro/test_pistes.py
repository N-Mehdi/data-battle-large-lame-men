"""Pistes de la nuit : classifieurs à colonnes auxiliaires et variantes d'extraction (aucun téléchargement)."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from nacre.eval import evaluer
from nacre.micro.features import PRETRAITEMENTS, ExtracteurConvNext, ExtracteurDinov2Reg, variantes_de
from nacre.micro.pistes import Agregation, Ascendant, Augmente, ChoixBloc, Durci, Episodique, HorsLot, PoidsEgaux, PropreVersPerturbe, Recentre, SansPriseDeVue, _sans_aux, tuiles_choisies
from nacre.micro.selection import avec_aux


@pytest.fixture(scope="module")
def jeu():
    """6 lots, 2 coquillages par lot, 3 grossissements x 2 images ; classe séparable, plus un décalage propre au lot."""
    rng = np.random.default_rng(0)
    lignes, X = [], []
    for lot in range(6):
        classe = "A" if lot % 2 == 0 else "B"
        decalage = rng.normal(0, 1.0, 12)
        for k in range(2):
            for g in ("200x200", "200x500", "200x1500"):
                for z in range(2 + 3 * (lot == 0)):  # le lot 0 a plus d'images
                    lignes.append(dict(id_ind=f"{lot}_{k}", piece="a", grossissement=g, nom_image=f"P_{lot}_{k}_{z}_{g}.tif"))
                    X.append(rng.normal(0, 1, 12) + decalage + (2.5 if classe == "A" else -2.5) * (np.arange(12) < 3))
    meta = pd.DataFrame(lignes)
    ind = meta[["id_ind"]].drop_duplicates().assign(
        lot=lambda d: d["id_ind"].str.split("_").str[0].astype(int),
        classe=lambda d: np.where(d["lot"] % 2 == 0, "A", "B"),
        ordre=lambda d: "o" + (d["lot"] % 3).astype(str))
    X = np.array(X, np.float32)
    return meta, X, ind, avec_aux(meta, X, dict(zip(ind["id_ind"], ind["lot"])))


@pytest.mark.parametrize("fabrique", [
    partial(PoidsEgaux, "coquillage"), partial(PoidsEgaux, "lot"), partial(HorsLot, 2), _sans_aux,
    partial(Agregation, "geo"), partial(Agregation, "mediane"), partial(Agregation, "vote"),
    partial(Episodique, 8, 30), partial(Episodique, 8, 0)])
def test_classifieurs_a_colonnes_auxiliaires(jeu, fabrique):
    meta, X, ind, Xa = jeu
    for split in ("ind", "lot"):
        res = evaluer(meta, Xa, ind, "classe", split, classifieur=fabrique, n_boot=0)
        assert res.bal_acc >= 0.9, (fabrique, split, res.bal_acc)
        assert np.allclose(res.preds[["p_A", "p_B"]].sum(axis=1), 1, atol=1e-3)


def test_episodique_apprend_entre_lots(jeu):
    _, _, _, Xa = jeu
    y = np.where(Xa[:, -2].astype(int) % 2 == 0, "A", "B")
    appris, temoin = Episodique(8, 30).fit(Xa, y), Episodique(8, 0).fit(Xa, y)
    assert appris.n_episodes_ == 30 and temoin.n_episodes_ == 0
    assert not np.allclose(appris.W_.numpy(), temoin.W_.numpy())  # la projection a bougé
    un_lot = Xa[:, -2].astype(int) < 2  # chaque taxon tenu par un seul lot : pas d'épisode possible, pas d'erreur
    assert Episodique(8, 30).fit(Xa[un_lot], y[un_lot]).n_episodes_ == 0
    assert Episodique(8, 30, seul="coquillage").fit(Xa[un_lot], y[un_lot]).n_episodes_ == 30  # coquillages partagés
    trois = Xa[:, -2].astype(int) < 3  # A tenu par deux lots, B par un seul
    assert Episodique(8, 30, seul="coquillage").fit(Xa[trois], y[trois]).predict_proba(Xa[trois]).shape == (trois.sum(), 2)


def test_horslot_retire_k_directions(jeu):
    _, _, ind, Xa = jeu
    y = np.where(Xa[:, -2].astype(int) % 2 == 0, "A", "B")
    m = HorsLot(2).fit(Xa, y)
    assert m.U_.shape == (2, 12) and np.allclose(m.U_ @ m.U_.T, np.eye(2), atol=1e-5)
    Z = m._projeter(m.echelle_.transform(Xa[:, :-3]))
    assert np.abs(Z @ m.U_.T).max() < 1e-4


def test_ascendant_additionne_les_taxons_fins(jeu):
    meta, X, ind, Xa = jeu
    codes = pd.Series(pd.factorize(meta["id_ind"])[0], index=meta["id_ind"].to_numpy()).groupby(level=0).first()
    fin = {int(codes[i]): f"{c}-{o}" for i, c, o in zip(ind["id_ind"], ind["classe"], ind["ordre"])}
    res = evaluer(meta, Xa, ind, "classe", "ind", classifieur=partial(Ascendant, fin), n_boot=0)
    assert res.bal_acc >= 0.9 and np.allclose(res.preds[["p_A", "p_B"]].sum(axis=1), 1, atol=1e-3)


def test_choix_bloc_prend_le_bloc_utile(jeu, tmp_path):
    meta, X, ind, _ = jeu
    bruit = np.random.default_rng(1).normal(0, 1, X.shape).astype(np.float32)
    Xa = avec_aux(meta, np.concatenate([bruit, X], axis=1), dict(zip(ind["id_ind"], ind["lot"])))
    journal = tmp_path / "choix.jsonl"
    res = evaluer(meta, Xa, ind, "classe", "lot", n_boot=0,
                  classifieur=partial(ChoixBloc, [12, 12], ["bruit", "utile"], journal=str(journal), etiquette="t"))
    assert res.bal_acc >= 0.9
    choix = pd.read_json(journal, lines=True)["choix"]
    assert len(choix) == 6 and (choix == "utile").all()


def test_propre_vers_perturbe(jeu):
    meta, X, ind, _ = jeu
    res = evaluer(meta, np.concatenate([X, X], axis=1), ind, "classe", "lot", classifieur=partial(PropreVersPerturbe, 12), n_boot=0)
    ref = evaluer(meta, X, ind, "classe", "lot", n_boot=0)
    assert (res.preds["predit"] == ref.preds["predit"]).all()
    perdu = evaluer(meta, np.concatenate([X, 0 * X], axis=1), ind, "classe", "lot", classifieur=partial(PropreVersPerturbe, 12), n_boot=0)
    assert perdu.bal_acc <= 0.6  # sans information au test, plus de signal


def test_pretraitements_et_couches():
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    rng = np.random.default_rng(0)
    t = rng.integers(30, 220, (224, 224, 3), dtype=np.uint8)
    for nom, f in PRETRAITEMENTS.items():
        s = f(t)
        assert s.shape == t.shape and s.dtype == np.uint8, nom
    g = PRETRAITEMENTS["grisnorm"]
    assert (g(t)[..., 0] == g(t)[..., 2]).all()
    # insensible à la luminosité et au contraste (à l'arrondi près), ce que « gris » seul n'est pas
    assert np.abs(g(t).astype(int) - g((t * 0.6).astype(np.uint8)).astype(int)).max() <= 3
    assert PRETRAITEMENTS["sombre"](t).mean() < t.mean() < PRETRAITEMENTS["clair"](t).mean()

    cfg = Dinov2WithRegistersConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                                    patch_size=14, image_size=224, num_register_tokens=4)
    modele = Dinov2WithRegistersModel(cfg)
    base = ExtracteurDinov2Reg(modele, device="cpu")([t])
    sonde = ExtracteurDinov2Reg(modele, device="cpu", couches=(2, 4))
    f = sonde([t])
    assert set(f) == {"c02-meanpatch", "c04-meanpatch", "mid-stdpatch"} and all(v.shape == (1, 32) for v in f.values())
    assert np.allclose(f["c02-meanpatch"], base["mid-meanpatch"], atol=1e-5)  # couche intermédiaire = bloc 2 sur 4
    assert np.allclose(f["c04-meanpatch"], base["meanpatch"], atol=1e-5)      # dernière couche
    gris = ExtracteurDinov2Reg(modele, device="cpu", pretraitement="gris")([t])
    assert not np.allclose(gris["cls"], base["cls"])
    assert variantes_de("dinov2reg-b-couches")[-1] == "mid-stdpatch" and variantes_de("dinov2reg-b-flou") == ("cls", "meanpatch", "mid-meanpatch")
    assert variantes_de("texture") == ("fft", "lbp", "glcm", "stats") and variantes_de("convnextv2-b") == ("meanpatch", "mid-meanpatch")


def test_convnext_meme_interface():
    from transformers import ConvNextV2Config, ConvNextV2Model

    ext = ExtracteurConvNext(ConvNextV2Model(ConvNextV2Config(depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 32, 64])), device="cpu")
    f = ext([np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)] * 2)
    assert f["meanpatch"].shape == (2, 64) and f["mid-meanpatch"].shape == (2, 32)


def test_augmente_apprend_sur_les_copies(jeu):
    """Un décalage constant ajouté au test trompe le modèle appris sur l'origine seule, pas celui qui a vu la copie décalée."""
    meta, X, ind, _ = jeu
    decale = X + 4.0 * (np.arange(12) < 3)  # pousse tout vers la classe A
    y = np.where(meta["id_ind"].str.split("_").str[0].astype(int) % 2 == 0, "A", "B")
    m = Augmente(12).fit(np.hstack([X, decale]), y)
    assert m.modele_[0].n_samples_seen_ == 2 * len(X)
    assert (m.predict(np.hstack([X, decale])) == y).mean() > 0.95  # prédit sur le bloc d'origine
    res = evaluer(meta, np.hstack([X, decale]), ind, "classe", "lot", classifieur=partial(Augmente, 12), n_boot=0)
    assert res.bal_acc >= 0.9


def test_recentre_efface_ce_qui_est_constant_dans_un_lot(jeu):
    """Ici chaque lot ne contient qu'une classe : une fois chaque lot recentré, la classe n'est plus lisible (hasard)."""
    meta, X, ind, Xa = jeu
    res = evaluer(meta, Xa, ind, "classe", "lot", classifieur=Recentre, n_boot=0)
    assert res.bal_acc <= 0.75
    Z = Recentre._centrer(Xa[:, :-3].astype(float), Xa[:, -2].astype(int))
    assert np.abs(Z[Xa[:, -2].astype(int) == 0].mean(axis=0)).max() < 1e-5


def test_sans_prise_de_vue_retire_la_part_predite(jeu):
    """Une colonne de description qui recopie une statistique de l'image est ramenée à zéro ; le reste est gardé."""
    meta, X, ind, _ = jeu
    rng = np.random.default_rng(0)
    S = rng.normal(size=(len(X), 3))
    F = np.concatenate([X, 5 * S[:, :1] + 2], axis=1)
    Z = np.concatenate([F, S], axis=1)
    y = np.arange(len(Z)) % 2
    m = SansPriseDeVue(F.shape[1]).fit(Z, y)
    R = m._residu(Z)
    assert np.abs(R[:, -1]).max() < 1e-3 and R[:, :-1].std() > 0.1
    autre = SansPriseDeVue(F.shape[1], colonnes=(1, 2)).fit(Z, y)  # la statistique recopiée n'est pas dans le groupe retiré
    assert np.abs(autre._residu(Z)[:, -1]).max() > 1
    res = evaluer(meta, Z, ind, "classe", "lot", classifieur=partial(SansPriseDeVue, F.shape[1], True), n_boot=0)
    assert res.bal_acc >= 0.75


def test_tuiles_choisies():
    meta = pd.DataFrame(dict(id_ind=["1_1"] * 6, piece="a", grossissement="200x200", nom_image=["a"] * 3 + ["b"] * 3))
    X = np.arange(6, dtype=np.float32)[:, None]
    nettete = np.array([0.0, 2.0, 1.0, 5.0, 3.0, 4.0])
    m, Xk = tuiles_choisies(meta, X, nettete, 2)
    assert list(m.nom_image) == ["a", "b"] and np.allclose(Xk[:, 0], [1.5, 4.0])
    m, Xk = tuiles_choisies(meta, X, nettete, 1, "floues")
    assert np.allclose(Xk[:, 0], [0.0, 4.0])


def test_durci_apprend_sur_les_blocs_choisis_et_teste_sur_un_autre(jeu):
    """Le bloc 1 est l'origine décalée : appris sur l'origine seule, le modèle s'y trompe ; appris aussi sur ce bloc, non."""
    meta, X, ind, _ = jeu
    decale = X.copy()
    decale[:, :3] *= -1  # le signal de classe est inversé dans la copie
    Z = np.concatenate([X, decale], axis=1)
    seul = evaluer(meta, Z, ind, "classe", "lot", classifieur=partial(Durci, X.shape[1], (0,), 1), n_boot=0)
    durci = evaluer(meta, Z, ind, "classe", "lot", classifieur=partial(Durci, X.shape[1], (1,), 1), n_boot=0)
    assert seul.bal_acc <= 0.25 and durci.bal_acc >= 0.75


def test_gains_d_exposition():
    import numpy as np

    from nacre.micro.features import GAINS, PRETRAITEMENTS, _decomposer

    t = np.full((4, 4, 3), 100, np.uint8)
    assert {n: int(PRETRAITEMENTS[n](t)[0, 0, 0]) for n in GAINS} == {"gain050": 50, "gain115": 115, "gain150": 150}
    assert PRETRAITEMENTS["gain150"](np.full((2, 2, 3), 200, np.uint8)).max() == 255  # saturation, comme un capteur
    assert _decomposer("dinov2reg-b-gain115") == ("dinov2reg-b", "gain115")


def test_gris_normalise_efface_un_gain_sans_saturation():
    import numpy as np

    from nacre.micro.features import PRETRAITEMENTS, _decomposer, pre_grisnorm

    t = np.random.default_rng(0).integers(40, 150, (32, 32, 3), dtype=np.uint8)  # x 1,3 reste sous 255 : aucun pixel saturé
    assert np.abs(PRETRAITEMENTS["clairnorm"](t).astype(int) - pre_grisnorm(t).astype(int)).max() <= 2
    assert _decomposer("dinov2reg-b-clairnorm") == ("dinov2reg-b", "clairnorm")
    assert _decomposer("dinov2reg-b-gain150norm") == ("dinov2reg-b", "gain150norm")


def test_descendant_pondere_par_le_niveau_du_dessus():
    """Unité : l'ordre « o2 » (classe B) l'emporte de peu au modèle fin, mais la classe A est sûre : le produit rend « o1 »."""
    from nacre.micro.pistes import Descendant

    class Fixe:
        def __init__(self, classes, P):
            self.classes_, self.P = np.array(classes), np.array(P)

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.repeat(self.P[None, :], len(X), axis=0)

    fabriques = iter([Fixe(["o1", "o2"], [0.45, 0.55]), Fixe(["A", "B"], [0.9, 0.1])])
    d = Descendant({0: "A", 1: "B"}, fabrique=lambda: next(fabriques))
    X = np.zeros((4, 5))            # 2 colonnes de features + 3 colonnes auxiliaires (grossissement, lot, coquillage)
    X[:, -1] = [0, 0, 1, 1]
    d.fit(X, np.array(["o1", "o1", "o2", "o2"]))
    P = d.predict_proba(X)
    assert np.allclose(P.sum(axis=1), 1) and (d.predict(X) == "o1").all() and P[0, 0] > 0.85


def test_nettete_egalisee_ramene_les_tuiles_nettes_a_la_cible():
    import numpy as np

    from nacre.micro.features import NETTETE_CIBLE, PRETRAITEMENTS, _decomposer, _gris01, _nettete

    rng = np.random.default_rng(0)
    nette = rng.integers(60, 200, (224, 224, 3), dtype=np.uint8)                      # bruit blanc : très nette
    moyenne = np.clip(120 + 40 * np.sin(np.arange(224) / 3.0)[None, :, None] + rng.normal(0, 4, (224, 224, 3)), 0, 255).astype(np.uint8)
    lisse = np.full((224, 224, 3), 128, np.uint8)                                      # déjà sous la cible : inchangée
    sortie = [PRETRAITEMENTS["netegale"](t) for t in (nette, moyenne, lisse)]
    for avant, apres in zip((nette, moyenne), sortie[:2]):
        assert _nettete(_gris01(avant)) > NETTETE_CIBLE + 0.4
        assert abs(_nettete(_gris01(apres)) - NETTETE_CIBLE) < 0.1
    assert (sortie[2] == lisse).all()
    assert _decomposer("dinov2reg-b-netegale") == ("dinov2reg-b", "netegale")


def test_dispersion_des_tuiles_par_image():
    import numpy as np
    import pandas as pd

    from nacre.micro.pistes import tuiles_dispersion

    meta = pd.DataFrame(dict(id_ind=["3_1"] * 4 + ["5_1"] * 2, piece="a", grossissement="200x200",
                             nom_image=["a", "a", "b", "b", "c", "c"], tuile=[0, 1, 0, 1, 0, 1]))
    X = np.array([[0, 1], [2, 1], [5, 5], [5, 5], [1, 0], [3, 4]], dtype=np.float32)
    m, moy, ect = tuiles_dispersion(meta, X)
    assert list(m.nom_image) == ["a", "b", "c"]
    assert np.allclose(moy, [[1, 1], [5, 5], [2, 2]]) and np.allclose(ect, [[1, 0], [0, 0], [1, 2]])

