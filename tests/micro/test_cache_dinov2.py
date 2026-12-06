"""Tests sur images factices et petit modèle aléatoire (pas de téléchargement).

Lancer : PYTHONPATH=src python -m pytest tests -q
"""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from nacre.micro.features import ExtracteurDinov2Reg, calculer_cache
from nacre.micro.tuiles import INCRUSTATIONS_MICRO, decouper, huit_symetries, lire_image


@pytest.fixture(scope="module")
def petit_modele():
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    cfg = Dinov2WithRegistersConfig(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
        patch_size=14, image_size=224, num_register_tokens=4,
    )
    return Dinov2WithRegistersModel(cfg)


def test_lire_image_formats(tmp_path):
    rng = np.random.default_rng(0)
    cas = {
        "u8_rgb": rng.integers(0, 256, (300, 400, 3), dtype=np.uint8),
        "u16_gris": rng.integers(0, 65536, (300, 400), dtype=np.uint16),
        "u8_canaux_devant": rng.integers(0, 256, (3, 300, 400), dtype=np.uint8),
        "u8_rgba": rng.integers(0, 256, (300, 400, 4), dtype=np.uint8),
        "pile_grise": rng.integers(0, 256, (3, 300, 400), dtype=np.uint8),  # 3 pages, pas du RVB
    }
    for nom, arr in cas.items():
        f = tmp_path / f"{nom}.tif"
        if nom == "u8_canaux_devant":
            tifffile.imwrite(f, arr, photometric="rgb", planarconfig="separate")
        elif nom == "pile_grise":
            tifffile.imwrite(f, arr, photometric="minisblack")
        else:
            tifffile.imwrite(f, arr)
        img = lire_image(f)
        assert img.shape == (300, 400, 3) and img.dtype == np.uint8, nom
    # pile grise : première page, répétée sur 3 canaux
    img = lire_image(tmp_path / "pile_grise.tif")
    assert (img[..., 0] == cas["pile_grise"][0]).all() and (img[..., 1] == img[..., 0]).all()
    # 12 bits stockés en 16 bits : échelle fixée par l'utilisateur, identique pour toutes les images
    f = tmp_path / "u12.tif"
    tifffile.imwrite(f, np.full((300, 400), 4095, np.uint16))
    assert lire_image(f, maxi=4095).min() == 255 and lire_image(f).max() < 20
    # flottant hors [0, 1] sans maxi : erreur explicite plutôt qu'une image blanche écartée en silence
    f = tmp_path / "flottant.tif"
    tifffile.imwrite(f, np.full((300, 400), 3000.0, np.float32))
    with pytest.raises(ValueError):
        lire_image(f)


def test_decouper():
    img = np.full((500, 700, 3), 128, np.uint8)
    img[:224, :] = 255  # première rangée de tuiles saturée -> écartée
    tuiles = decouper(img, taille=224, max_tuiles=0)
    assert len(tuiles) == 3  # grille 2x3, première rangée écartée
    assert all(t.pixels.shape == (224, 224, 3) for t in tuiles)
    assert decouper(np.zeros((100, 100, 3), np.uint8)) == []
    assert len(decouper(np.full((2000, 2000, 3), 100, np.uint8), max_tuiles=5)) == 5
    assert len(decouper(np.full((1000, 1000, 3), 100, np.uint8), reduction=2)) == 4


def test_incrustations_exclues():
    """Format réel des images micro : 1536 x 2048. Aucune tuile ne doit toucher date, objectif ou échelle."""
    img = np.full((1536, 2048, 3), 120, np.uint8)
    toutes = decouper(img, max_tuiles=0)
    gardees = decouper(img, max_tuiles=0, exclure=INCRUSTATIONS_MICRO)
    assert len(toutes) == 54 and len(gardees) == 46
    for t in gardees:
        for x0, y0, x1, y1 in INCRUSTATIONS_MICRO:
            assert not (t.x < x1 * 2048 and t.x + 224 > x0 * 2048 and t.y < y1 * 1536 and t.y + 224 > y0 * 1536)


def test_symetries_distinctes():
    t = np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3)
    s = huit_symetries(t)
    assert len(s) == 8 and len({x.tobytes() for x in s}) == 8


def test_extracteur(petit_modele):
    ext = ExtracteurDinov2Reg(petit_modele, device="cpu")
    tuiles = [np.random.default_rng(i).integers(0, 256, (224, 224, 3), dtype=np.uint8) for i in range(3)]
    f = ext(tuiles)
    assert set(f) == {"cls", "meanpatch", "mid-meanpatch"}
    assert all(v.shape == (3, 32) and v.dtype == np.float32 for v in f.values())
    # déterministe
    assert np.allclose(ext(tuiles)["cls"], f["cls"])


@pytest.mark.parametrize("symetries", [False, True])
def test_calculer_cache(tmp_path, petit_modele, symetries):
    rng = np.random.default_rng(1)
    lignes = []
    for lot, ind in [(3, 1), (3, 2), (5, 1)]:
        for g in ("200x200", "200x500"):
            nom = f"P{lot}_{ind}_{g}.tif"
            (tmp_path / "Images" / "micro" / f"lot{lot}_ind{ind}").mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(tmp_path / "Images" / "micro" / f"lot{lot}_ind{ind}" / nom,
                             rng.integers(20, 230, (480, 640, 3), dtype=np.uint8))
            lignes.append(dict(nom_image=nom, lot=lot, individu=ind, id_ind=f"{lot}_{ind}", piece="a",
                               grossissement=g, chemin=f"Images/micro/lot{lot}_ind{ind}/{nom}"))
    sorties = calculer_cache(pd.DataFrame(lignes), tmp_path, tmp_path / "cache", modele=petit_modele,
                             max_tuiles=4, symetries=symetries, device="cpu", exclure=())
    assert len(sorties) == 3
    for chemin in sorties.values():
        df = pd.read_parquet(chemin)
        assert len(df) == 6 * 4  # 6 images, grille 2x2 = 4 tuiles
        assert df["id_ind"].nunique() == 3
        assert {"nom_image", "lot", "individu", "id_ind", "piece", "grossissement", "tuile", "f0", "f31"} <= set(df.columns)
        assert df["f0"].dtype == np.float32
        assert "r1-n4" in chemin.name
        fiche = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
        assert fiche["n_tuiles"] == 24 and fiche["symetries_d4"] == symetries
    # deuxième appel : relu, pas recalculé
    mtime = sorties["cls"].stat().st_mtime
    calculer_cache(pd.DataFrame(lignes), tmp_path, tmp_path / "cache", modele=petit_modele,
                   symetries=symetries, device="cpu", exclure=())
    assert sorties["cls"].stat().st_mtime == mtime


def test_image_illisible_et_essai(tmp_path, petit_modele):
    tifffile.imwrite(tmp_path / "ok.tif", np.full((480, 480, 3), 100, np.uint8))
    (tmp_path / "casse.tif").write_bytes(b"pas un tiff")
    base = dict(lot=3, individu=1, id_ind="3_1", piece="a", grossissement="200x200")
    images = pd.DataFrame([base | {"nom_image": n, "chemin": n} for n in ("casse.tif", "ok.tif")])
    sorties = calculer_cache(images, tmp_path, tmp_path / "cache", modele=petit_modele, max_tuiles=4,
                             device="cpu", exclure=(), limite=2)
    assert all("essai" in p.parts for p in sorties.values())
    fiche = json.loads(sorties["cls"].with_suffix(".json").read_text(encoding="utf-8"))
    assert len(fiche["erreurs"]) == 1 and fiche["n_tuiles"] == 4


def test_texture(tmp_path):
    from nacre.micro.texture import ExtracteurTexture

    rng = np.random.default_rng(0)
    lisse = np.full((224, 224, 3), 120, np.uint8) + rng.integers(0, 3, (224, 224, 3), dtype=np.uint8)
    x = np.arange(224)
    rayures = np.repeat((127 + 100 * np.sin(2 * np.pi * x / 8))[None, :, None], 224, axis=0).repeat(3, axis=2).astype(np.uint8)
    f = ExtracteurTexture()([lisse, rayures])
    assert {k: v.shape for k, v in f.items()} == {"fft": (2, 22), "lbp": (2, 54), "glcm": (2, 20), "stats": (2, 11)}
    assert all(np.isfinite(v).all() for v in f.values())
    bande = int(np.argmax(f["fft"][1, :20]))  # période de 8 px = 0,125 cycle/px
    bornes = np.geomspace(2 / 224, 0.5, 21)
    assert bornes[bande] <= 0.125 < bornes[bande + 1]
    assert f["fft"][1, 21] > f["fft"][0, 21]  # rayures plus anisotropes qu'un bruit

    tifffile.imwrite(tmp_path / "a.tif", rng.integers(20, 230, (480, 480, 3), dtype=np.uint8))
    images = pd.DataFrame([dict(nom_image="a.tif", chemin="a.tif", lot=3, individu=1, id_ind="3_1", piece="a",
                                grossissement="200x200")])
    sorties = calculer_cache(images, tmp_path, tmp_path / "cache", extracteur="texture", max_tuiles=4, exclure=())
    assert sorted(sorties) == ["fft", "glcm", "lbp", "stats"]
    assert sorties["lbp"].name == "texture__tile224-r1-n4-lbp.parquet" and len(pd.read_parquet(sorties["lbp"])) == 4


def test_dinov3_meme_interface():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    cfg = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                          patch_size=16, image_size=224, num_register_tokens=4)
    ext = ExtracteurDinov2Reg(DINOv3ViTModel(cfg), device="cpu")
    f = ext([np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)])
    assert all(v.shape == (1, 32) for v in f.values()) and ext.n_registres == 4
