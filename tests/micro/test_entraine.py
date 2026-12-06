"""Second ordre et réseau entraîné, sur images factices et petit modèle aléatoire (pas de téléchargement)."""

import copy

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch

from nacre.micro.entraine import ReseauEntraine, images_du_cache, preparer


@pytest.fixture(scope="module")
def petit_modele():
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    torch.manual_seed(0)
    cfg = Dinov2WithRegistersConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                                    patch_size=14, image_size=224, num_register_tokens=4)
    return Dinov2WithRegistersModel(cfg)


def test_preparer_puis_entrainer(tmp_path, petit_modele):
    rng = np.random.default_rng(1)
    lignes = []
    for lot, ind, gris in [(3, 1, 60), (3, 2, 60), (5, 1, 180), (5, 2, 180)]:
        for g in ("200x200", "200x500"):
            nom = f"P{lot}_{ind}_{g}.tif"
            dossier = tmp_path / "micro" / f"lot{lot}_ind{ind}"
            dossier.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(dossier / nom, np.clip(gris + rng.integers(-40, 40, (480, 640, 3)), 0, 255).astype(np.uint8))
            lignes.append(dict(nom_image=nom, lot=lot, individu=ind, id_ind=f"{lot}_{ind}", piece="a", grossissement=g,
                               chemin=f"micro/lot{lot}_ind{ind}/{nom}"))
    s = preparer(tmp_path, tmp_path / "cache", modele=petit_modele, max_tuiles=4, k=8, images=pd.DataFrame(lignes), exclure=())
    cov = pd.read_parquet(s["cov"])
    assert len(cov) == 8 * 4 and s["n_tuiles"] == 32
    assert sum(c.startswith("f") and c[1:].isdigit() for c in cov.columns) == 8 * 9 // 2  # triangle supérieur 8 x 8
    jetons = np.load(s["jetons"], mmap_mode="r")
    assert jetons.shape == (32, 1 + 4 + 256, 32) and np.isfinite(jetons[:32]).all()

    meta, debuts, comptes = images_du_cache(s["cov"])
    assert len(meta) == 8 and list(comptes) == [4] * 8 and list(debuts) == list(range(0, 32, 4))
    X = np.arange(8, dtype=float)[:, None]
    y = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    avant = copy.deepcopy(petit_modele.encoder.layer[-1].state_dict())
    for blocs in (2, 0):
        clf = ReseauEntraine(s["jetons"], debuts, comptes, modele=petit_modele, blocs=blocs, epoques=2, tuiles=2, lot=4,
                             lr_blocs=1e-3, bavard=False).fit(X, y)
        P = clf.predict_proba(X)
        assert P.shape == (8, 2) and np.allclose(P.sum(axis=1), 1) and list(clf.classes_) == ["a", "b"]
        change = any(not torch.equal(v, avant[k]) for k, v in clf.blocs_[-1].state_dict().items())
        assert change == (blocs == 2)  # blocs entraînés seulement si demandé
    # le modèle d'origine n'est jamais modifié (chaque pli repart des poids préentraînés)
    assert all(torch.equal(v, avant[k]) for k, v in petit_modele.encoder.layer[-1].state_dict().items())
