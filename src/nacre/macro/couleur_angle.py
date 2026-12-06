"""T05 / T07 / T12 : de la pile de poses à la couleur en fonction de l'angle d'éclairage.

Pour chaque coquillage et chaque angle (0 à 90°) :
1. fusion des temps de pose en radiance relative : sRGB -> linéaire, divisé par (temps de pose / ouverture²),
   moyenne pondérée des poses où le pixel n'est ni saturé ni dans le noir ;
2. masque de la pièce : seuil d'Otsu sur le log de la radiance maximale sur les angles, plus grande composante ;
3. descripteurs dans le masque : luminance, chroma et teinte (CIELAB relatif), part de pixels très colorés ;
4. profil angulaire par pixel -> indice d'iridescence = déplacement moyen de la chromaticité (a*, b*) d'un
   angle au suivant, pondéré par la luminance.
Sorties : `<cache>/macro/couleur-angle__reduit8.parquet` (une ligne par coquillage x angle),
`<cache>/macro/hdr8/<sous_dossier>.npz` (radiance par angle + masque), figures et GIF dans reports/figures/.
Pas de charte couleur : les valeurs sont relatives (même appareil, mêmes réglages pour tous les coquillages).

    PYTHONPATH=src python -m nacre.macro.couleur_angle --racine <...>/dataset_etudiants --cache ~/work/cache --figures reports/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.common import style

from .reduire import chemin_reduit, images_macro


def srgb_vers_lineaire(u8: np.ndarray) -> np.ndarray:
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lineaire_vers_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def fusion_poses(images: list[np.ndarray], expositions: list[float]) -> np.ndarray:
    """Radiance relative (H, W, 3). expositions = temps de pose / ouverture² de chaque image."""
    num = np.zeros(images[0].shape, np.float32)
    den = np.zeros(images[0].shape[:2], np.float32)
    plus_longue = int(np.argmax(expositions))
    for k, (img, e) in enumerate(zip(images, expositions)):
        maxi, mini = img.max(axis=-1), img.min(axis=-1)
        w = ((maxi < 245) & (mini > 6)).astype(np.float32)  # ni saturé ni dans le bruit
        if k == plus_longue:
            w = np.maximum(w, (maxi < 245).astype(np.float32))  # zones sombres : on garde la pose la plus longue
        num += w[..., None] * srgb_vers_lineaire(img) / e
        den += w
    plus_courte = int(np.argmin(expositions))
    secours = srgb_vers_lineaire(images[plus_courte]) / expositions[plus_courte]  # saturé partout : pose la plus courte
    return np.where(den[..., None] > 0, num / np.maximum(den, 1e-6)[..., None], secours)


def masque_piece(radiances: np.ndarray) -> np.ndarray:
    """radiances : (A, H, W, 3). Pièce = pixels nettement plus clairs que le fond noir, plus grande composante."""
    from scipy import ndimage
    from skimage.filters import threshold_otsu

    lum = np.log10(np.median(radiances.mean(axis=-1), axis=0) + 1e-6)
    m = lum > threshold_otsu(lum)
    m = ndimage.binary_opening(m, iterations=2)
    etiquettes, n = ndimage.label(m)
    if n == 0:
        return m
    tailles = ndimage.sum(m, etiquettes, range(1, n + 1))
    m = etiquettes == (1 + int(np.argmax(tailles)))
    return ndimage.binary_erosion(ndimage.binary_fill_holes(m), iterations=2)  # on évite le bord (flou, ombre)


def lineaire_vers_lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) à partir de RVB linéaire supposé sRGB, blanc = 1."""
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = rgb @ M.T / np.array([0.9505, 1.0, 1.089], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 1e-9)), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def charger_alignees(m: pd.DataFrame, cache: Path, f: int) -> tuple[dict, int]:
    """Images réduites d'un coquillage, toutes dans la même orientation.

    Certaines images sont enregistrées tournées de 90° (portrait au lieu de paysage). L'orientation majoritaire
    sert de référence ; pour les autres, on garde la rotation (+90° ou -90°) la mieux corrélée à la référence.
    Renvoie ({nom_image: image}, nombre d'images tournées).
    """
    imgs = {r.nom_image: np.load(chemin_reduit(cache, f, r.sous_dossier, r.nom_image)) for r in m.itertuples()}
    formes = pd.Series([v.shape[:2] for v in imgs.values()]).value_counts()
    forme = formes.index[0]
    if len(formes) == 1:
        return imgs, 0
    norme = lambda g: (g - g.mean()) / (g.std() + 1e-6)
    ref = np.mean([norme(np.log1p(v.mean(axis=-1))) for v in imgs.values() if v.shape[:2] == forme], axis=0)
    n = 0
    for nom, v in imgs.items():
        if v.shape[:2] == forme:
            continue
        candidats = [np.rot90(v, 1), np.rot90(v, 3)]
        scores = [float((norme(np.log1p(c.mean(axis=-1))) * ref).mean()) if c.shape[:2] == forme else -np.inf for c in candidats]
        imgs[nom] = np.ascontiguousarray(candidats[int(np.argmax(scores))])
        n += 1
    return {k: v for k, v in imgs.items() if v.shape[:2] == forme}, n


def radiances_coquillage(m: pd.DataFrame, cache: Path, f: int = 8, poses: str = "toutes") -> tuple[np.ndarray, list, int, pd.DataFrame]:
    """Radiance par angle (A, H, W, 3), angles, nombre d'images tournées, tableau des images lisibles.

    poses : « toutes » (fusion), ou une seule pose par angle : « courte », « mediane », « longue ».
    """
    m = m[[chemin_reduit(cache, f, r.sous_dossier, r.nom_image).exists() for r in m.itertuples()]]
    angles = sorted(m["angle_illumination"].dropna().unique())
    toutes, n_tournees = charger_alignees(m, cache, f)
    radiances = []
    for a in angles:
        sous = m[m["angle_illumination"] == a]
        sous = sous[sous["nom_image"].isin(toutes)]
        sous = sous.assign(_expo=sous["vitesse_obturation_s"] / pd.to_numeric(sous["ouverture"]) ** 2)
        if poses != "toutes":
            tri = sous.sort_values("_expo", kind="stable")
            sous = tri.iloc[[{"courte": 0, "mediane": len(tri) // 2, "longue": len(tri) - 1}[poses]]]
        imgs = [toutes[n] for n in sous["nom_image"]]
        radiances.append(fusion_poses(imgs, sous["_expo"].tolist()))
    return np.stack(radiances), angles, n_tournees, m


def indice_iridescence(lab: np.ndarray, masque: np.ndarray) -> float:
    """Déplacement moyen de la chromaticité (a*, b*) d'un angle au suivant, pondéré par la clarté. lab : (A, H, W, 3)."""
    L, a_, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
    d = np.hypot(np.diff(a_, axis=0), np.diff(b_, axis=0))  # (A-1, H, W)
    w = np.minimum(L[:-1], L[1:]).clip(0, None)
    return float((d * w)[:, masque].sum() / (w[:, masque].sum() + 1e-9))


def traiter_coquillage(m: pd.DataFrame, cache: Path, f: int = 8) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list]:
    R, angles, n_tournees, m = radiances_coquillage(m, cache, f)  # (A, H, W, 3)
    masque = masque_piece(R)
    # Échelle commune à tous les coquillages (mêmes conditions de prise de vue) : aucune normalisation par pièce.
    lab = lineaire_vers_lab(R * ECHELLE)
    L, a_, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a_, b_)
    lignes = []
    for k, ang in enumerate(angles):
        Lm, Cm = L[k][masque], chroma[k][masque]
        poids = np.maximum(Lm, 0) + 1e-6
        lignes.append({
            "angle_illumination": float(ang), "n_poses": int((m["angle_illumination"] == ang).sum()),
            "n_pixels": int(masque.sum()),
            "log_radiance": float(np.log10(R[k][masque].mean() + 1e-9)),
            "L_moy": float(Lm.mean()), "L_p95": float(np.percentile(Lm, 95)),
            "chroma_moy": float(Cm.mean()), "chroma_p95": float(np.percentile(Cm, 95)),
            "a_moy": float(np.average(a_[k][masque], weights=poids)), "b_moy": float(np.average(b_[k][masque], weights=poids)),
            "part_coloree": float((Cm > 20).mean()),
            "part_speculaire": float((Lm > 90).mean()),
        })
    df = pd.DataFrame(lignes)
    df["n_images_tournees"] = n_tournees
    # Iridescence : la couleur d'un même point change-t-elle quand la lumière tourne ?
    df["iridescence"] = indice_iridescence(lab, masque)
    return df, R, masque, angles


ECHELLE = 1.0  # fixée dans main() sur l'ensemble des coquillages


def _vignette(R_k: np.ndarray, masque: np.ndarray, boite, gain: float) -> np.ndarray:
    y0, y1, x0, x1 = boite
    img = lineaire_vers_srgb(R_k[y0:y1, x0:x1] * gain)
    return (img * 255).astype(np.uint8)


def _boite(masque: np.ndarray, marge: int = 12):
    ys, xs = np.where(masque)
    if len(ys) == 0:
        return 0, masque.shape[0], 0, masque.shape[1]
    return max(ys.min() - marge, 0), min(ys.max() + marge, masque.shape[0]), max(xs.min() - marge, 0), min(xs.max() + marge, masque.shape[1])


def main() -> None:
    global ECHELLE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, nargs="+", required=True, help="un ou plusieurs jeux (etudiants, jury)")
    p.add_argument("--cache", type=Path, nargs="+", required=True, help="le cache de chaque jeu, dans le même ordre")
    p.add_argument("--facteur", type=int, default=8)
    p.add_argument("--figures", type=Path, default=Path("reports/figures"))
    p.add_argument("--sortie", type=Path, default=Path("reports/macro_couleur_angle.csv"))
    a = p.parse_args()
    plt = style.appliquer()
    from PIL import Image

    jeux = []
    for racine, cache in zip(a.racine, a.cache):
        m = images_macro(racine)
        for sd, sous in m.groupby("sous_dossier"):
            jeux.append((racine.name, cache, sd, sous))
    # Échelle commune : 1re passe pour trouver le 99,5e centile de radiance dans les pièces, tous coquillages confondus.
    ECHELLE = 1.0
    passes = [traiter_coquillage(sous, cache, a.facteur) for _, cache, _, sous in jeux]
    hauts = [np.percentile(R[:, masque].max(axis=-1), 99.5) for _, R, masque, _ in passes]
    ECHELLE = float(1.0 / np.median(hauts))
    print(f"échelle commune : {ECHELLE:.4g}", flush=True)

    tout = []
    a.figures.mkdir(parents=True, exist_ok=True)
    for (jeu, cache, sd, sous), (_, R, masque, angles) in zip(jeux, passes):
        df, _, _, _ = traiter_coquillage(sous, cache, a.facteur)
        r0 = sous.iloc[0]
        df.insert(0, "jeu", jeu)
        df.insert(1, "sous_dossier", sd)
        df.insert(2, "id_ind", r0["id_ind"])
        for c in ("lot", "individu", "piece"):
            df[c] = r0[c]
        for n in ("classe", "ordre", "famille", "genre"):
            df[n] = r0[n] if n in sous.columns else "?"
        tout.append(df)
        sortie_npz = Path(cache) / "macro" / f"hdr{a.facteur}" / f"{sd}.npz"
        sortie_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sortie_npz, radiance=R.astype(np.float32), masque=masque, angles=np.array(angles))
        # Bande des 10 angles (même gain pour tous les coquillages) + GIF d'iridescence.
        boite = _boite(masque)
        vignettes = [_vignette(R[k], masque, boite, ECHELLE) for k in range(len(angles))]
        bande = Image.fromarray(np.concatenate(vignettes, axis=1))
        bande.thumbnail((2600, 400))
        bande.save(a.figures / f"macro_angles_{jeu.replace('dataset_', '')}_{sd}.jpg", quality=85)
        images = [Image.fromarray(v) for v in vignettes]
        images[0].save(a.figures / f"macro_iridescence_{jeu.replace('dataset_', '')}_{sd}.gif", save_all=True,
                       append_images=images[1:] + images[-2:0:-1], duration=180, loop=0)
        print("traité", jeu, sd, f"{int(masque.sum())} pixels dans le masque", flush=True)

    res = pd.concat(tout, ignore_index=True)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(a.sortie, index=False)
    cache0 = Path(a.cache[0]) / "macro"
    res.to_parquet(cache0 / f"couleur-angle__reduit{a.facteur}.parquet", index=False)

    # Courbes couleur-angle : un panneau par grandeur, une courbe par coquillage (identité = couleur + étiquette directe).
    grandeurs = [("L_moy", "clarté moyenne L*"), ("chroma_moy", "chroma moyenne"), ("part_coloree", "part de pixels très colorés"),
                 ("part_speculaire", "part de pixels en reflet")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    ids = list(res["sous_dossier"].unique())
    for ax, (col, nom) in zip(axes, grandeurs):
        for k, sd in enumerate(ids):
            s = res[res["sous_dossier"] == sd]
            etiq = f"{s['id_ind'].iloc[0]} {s['genre'].iloc[0] if s['genre'].iloc[0] not in ('?', 'Inconnu') else s['ordre'].iloc[0]}"
            ax.plot(s["angle_illumination"], s[col], color=style.SERIE[k % 8], marker="o", markersize=4, label=etiq)
        ax.set_title(nom, fontsize=10.5)
        ax.set_xlabel("angle d'éclairage (°)")
        ax.set_xticks(range(0, 91, 10))
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Réflectance macro : couleur en fonction de l'angle d'éclairage (6 coquillages du lot 20, valeurs relatives)",
                 x=0.01, ha="left", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(a.figures / "macro_courbes_couleur_angle.png", dpi=150)
    plt.close(fig)
    print(res.groupby("sous_dossier")[["iridescence", "chroma_moy", "L_moy"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
