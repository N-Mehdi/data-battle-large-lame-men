"""Descripteurs de texture classiques sur les tuiles micro : témoin sans réseau de neurones (T09).

Quatre variantes, chacune dans son parquet :
- `fft`   : profil radial du spectre de puissance (20 bandes log) + puissance totale + anisotropie ;
- `lbp`   : histogrammes de motifs binaires locaux uniformes, rayons 1, 2, 3 ;
- `glcm`  : matrices de cooccurrence (32 niveaux, distances 1/2/4/8 px, moyenne sur 4 directions) ;
- `stats` : luminosité, contraste, couleur moyenne, netteté. Sert de **sonde de confondants** : si ces
            grandeurs « techniques » suffisent à prédire le taxon ou le lot, un réseau peut les apprendre aussi.
Les trois premières ne voient que les niveaux de gris et sont peu sensibles à l'orientation.
"""

from __future__ import annotations

import numpy as np

N_BANDES = 20


def _gris(pixels: np.ndarray) -> np.ndarray:
    return pixels.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0


def desc_fft(g: np.ndarray) -> np.ndarray:
    n = g.shape[0]
    fen = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * fen))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(np.fft.fftfreq(n)), indexing="ij")
    r = np.hypot(fx, fy)
    bornes = np.geomspace(2.0 / n, 0.5, N_BANDES + 1)
    bandes = np.array([P[(r >= a) & (r < b)].sum() for a, b in zip(bornes[:-1], bornes[1:])])
    total = bandes.sum() + 1e-12
    theta = np.mod(np.arctan2(fy, fx), np.pi)
    utile = (r >= 2.0 / n) & (r < 0.5)
    secteurs = np.array([P[utile & (theta >= k * np.pi / 8) & (theta < (k + 1) * np.pi / 8)].sum() for k in range(8)])
    anisotropie = (secteurs.max() - secteurs.min()) / (secteurs.sum() + 1e-12)
    return np.concatenate([bandes / total, [np.log10(total), anisotropie]]).astype(np.float32)


def desc_lbp(g: np.ndarray) -> np.ndarray:
    from skimage.feature import local_binary_pattern

    g8 = (g * 255).astype(np.uint8)
    out = []
    for p, r in ((8, 1), (16, 2), (24, 3)):
        codes = local_binary_pattern(g8, p, r, method="uniform")
        out.append(np.bincount(codes.astype(int).ravel(), minlength=p + 2)[: p + 2] / codes.size)
    return np.concatenate(out).astype(np.float32)


def desc_glcm(g: np.ndarray) -> np.ndarray:
    from skimage.feature import graycomatrix, graycoprops

    q = np.clip((g * 32).astype(np.uint8), 0, 31)
    m = graycomatrix(q, distances=[1, 2, 4, 8], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                     symmetric=True, normed=True)
    props = [graycoprops(m, p).mean(axis=1) for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")]
    return np.concatenate(props).astype(np.float32)


def desc_stats(pixels: np.ndarray, g: np.ndarray) -> np.ndarray:
    c = g - g.mean()
    ecart = g.std() + 1e-6
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    rvb = pixels.reshape(-1, 3).astype(np.float32) / 255.0
    return np.concatenate([[g.mean(), g.std(), (c ** 3).mean() / ecart ** 3, (c ** 4).mean() / ecart ** 4],
                           rvb.mean(axis=0), rvb.std(axis=0), [np.log10(lap.var() + 1e-12)]]).astype(np.float32)


class ExtracteurTexture:
    """Même interface que les extracteurs profonds : liste de tuiles (T, T, 3) uint8 -> {variante: (n, D)}."""

    variantes = ("fft", "lbp", "glcm", "stats")
    nom = "texture (FFT radiale, LBP uniformes, GLCM, statistiques)"
    device = "cpu"

    def fiche(self) -> dict:
        return {"descripteurs": "voir src/nacre/micro/texture.py", "niveaux_de_gris": "0.299 R + 0.587 V + 0.114 B"}

    def __call__(self, tuiles: list[np.ndarray]) -> dict[str, np.ndarray]:
        lignes = {v: [] for v in self.variantes}
        for p in tuiles:
            g = _gris(p)
            lignes["fft"].append(desc_fft(g))
            lignes["lbp"].append(desc_lbp(g))
            lignes["glcm"].append(desc_glcm(g))
            lignes["stats"].append(desc_stats(p, g))
        return {v: np.stack(x) for v, x in lignes.items()}
