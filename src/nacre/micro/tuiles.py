"""Lecture des images micro (TIFF) et découpage en tuiles.

Principes (docs/pistes-par-role.md, section micro) :
- tuiles carrées à la résolution native, sans redimensionnement par défaut
  (le grossissement porte l'information d'échelle) ;
- aucune normalisation de couleur par image : seule la profondeur de bits est ramenée à 8 bits ;
- positions déterministes (grille régulière), donc reproductibles d'une machine à l'autre.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile


# Incrustations du microscope sur les images micro (vues le 4 déc.), en coordonnées relatives
# (x0, y0, x1, y1) : date de prise de vue en haut à gauche, nom de l'objectif en bas à gauche,
# barre d'échelle en bas à droite. Une tuile qui en touche une est écartée : sinon le modèle peut
# apprendre la date (donc la session, donc le lot) au lieu de la nacre.
INCRUSTATIONS_MICRO = ((0.0, 0.0, 0.16, 0.07), (0.0, 0.92, 0.22, 1.0), (0.80, 0.70, 1.0, 1.0))


@dataclass(frozen=True)
class Tuile:
    indice: int  # position dans la grille complète de l'image (ligne par ligne)
    y: int
    x: int
    pixels: np.ndarray  # (taille, taille, 3) uint8


def _vers_yxc(arr: np.ndarray, axes: str) -> np.ndarray:
    """Remet un tableau tifffile (axes du type 'YXS', 'CYX', 'ZYX', 'TZCYXS'...) en (Y, X, canaux)."""
    axes = axes.upper()
    # Axes hors image (pages, Z, temps...) : premier plan seulement.
    while len(axes) > 0 and axes[0] not in "YXSC":
        arr, axes = arr[0], axes[1:]
    if "C" in axes and "S" in axes:  # cas rare : garder le premier plan C
        i = axes.index("C")
        arr, axes = np.take(arr, 0, axis=i), axes.replace("C", "")
    axes = axes.replace("C", "S")
    if "S" not in axes:
        arr, axes = arr[..., None], axes + "S"
    ordre = [axes.index(a) for a in "YXS"]
    return np.transpose(arr, ordre)


def lire_image(chemin: str | Path, maxi: float | None = None) -> np.ndarray:
    """Lit un TIFF et renvoie un tableau (H, W, 3) uint8.

    Les axes viennent des métadonnées du TIFF (pas de devinette sur la forme).
    maxi : valeur codant le blanc, FIXÉE POUR TOUT LE JEU (ex. 4095 pour du 12 bits stocké en 16 bits).
    Par défaut, le maximum du type entier. Jamais de normalisation par image : les couleurs restent
    comparables d'une image à l'autre.
    Niveaux de gris : répétés sur 3 canaux ; alpha : retiré.
    """
    with tifffile.TiffFile(str(chemin)) as tf:
        serie = tf.series[0]
        img = _vers_yxc(serie.asarray(), serie.axes)
    if img.shape[-1] == 4:
        img = img[..., :3]
    elif img.shape[-1] == 2:  # gris + alpha
        img = img[..., :1]
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    if img.shape[-1] != 3:
        raise ValueError(f"{chemin} : {img.shape[-1]} canaux, cas non prévu")

    if img.dtype == np.uint8 and maxi in (None, 255):
        return np.ascontiguousarray(img)
    if maxi is None:
        if np.issubdtype(img.dtype, np.integer):
            maxi = np.iinfo(img.dtype).max
        elif float(img.max()) <= 1.0:
            maxi = 1.0
        else:
            raise ValueError(f"{chemin} : image flottante de maximum {float(img.max()):.1f}, passer `maxi`")
    return (img.astype(np.float32) * (255.0 / maxi)).round().clip(0, 255).astype(np.uint8)


def positions_grille(hauteur: int, largeur: int, taille: int) -> list[tuple[int, int]]:
    """Grille régulière de tuiles sans chevauchement, centrée dans l'image."""
    ny, nx = hauteur // taille, largeur // taille
    if ny == 0 or nx == 0:
        return []
    oy = (hauteur - ny * taille) // 2
    ox = (largeur - nx * taille) // 2
    return [(oy + i * taille, ox + j * taille) for i in range(ny) for j in range(nx)]


def tuile_valide(pixels: np.ndarray, seuil_sature: float = 0.5, seuil_noir: float = 0.5) -> bool:
    """Écarte les tuiles majoritairement saturées (reflet) ou noires (hors pièce, bord)."""
    gris = pixels.mean(axis=-1)
    return (gris >= 250).mean() < seuil_sature and (gris <= 5).mean() < seuil_noir


def choisir_reparties(n: int, max_n: int) -> list[int]:
    """max_n indices régulièrement répartis parmi n (déterministe)."""
    if max_n <= 0 or n <= max_n:
        return list(range(n))
    return sorted({int(round(v)) for v in np.linspace(0, n - 1, max_n)})


def decouper(
    img: np.ndarray,
    taille: int = 224,
    max_tuiles: int = 16,
    reduction: int = 1,
    exclure: tuple = (),
) -> list[Tuile]:
    """Découpe une image en tuiles valides.

    reduction : facteur de sous-échantillonnage appliqué avant le découpage (1 = résolution native).
    max_tuiles : nombre maximal de tuiles gardées, réparties sur toute l'image (0 = toutes).
    exclure : rectangles relatifs (x0, y0, x1, y1) à éviter, ex. INCRUSTATIONS_MICRO.
    L'indice d'une tuile est sa position dans la grille complète : il ne dépend pas de max_tuiles.
    """
    if reduction > 1:
        h, w = img.shape[:2]
        h2, w2 = h // reduction, w // reduction
        img = img[: h2 * reduction, : w2 * reduction]
        img = img.reshape(h2, reduction, w2, reduction, 3).mean(axis=(1, 3)).round().astype(np.uint8)

    h, w = img.shape[:2]
    interdits = [(x0 * w, y0 * h, x1 * w, y1 * h) for x0, y0, x1, y1 in exclure]
    positions = positions_grille(h, w, taille)
    valides = []
    for k, (y, x) in enumerate(positions):
        if any(x < bx1 and x + taille > bx0 and y < by1 and y + taille > by0 for bx0, by0, bx1, by1 in interdits):
            continue
        p = img[y : y + taille, x : x + taille]
        if tuile_valide(p):
            valides.append(Tuile(k, y, x, np.ascontiguousarray(p)))
    return [valides[i] for i in choisir_reparties(len(valides), max_tuiles)]


def huit_symetries(pixels: np.ndarray) -> list[np.ndarray]:
    """Les 8 rotations/symétries d'une tuile (groupe diédral D4). L'orientation d'une micrographie est arbitraire."""
    out = []
    for flip in (False, True):
        base = pixels[:, ::-1] if flip else pixels
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(base, k)))
    return out
