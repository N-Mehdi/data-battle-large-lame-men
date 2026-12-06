"""T05 (1re étape) : images macro réduites, calculées une fois, et planches-contact pour les regarder.

Les TIFF macro font 5520 x 8288 px (46 Mpx). Pour la couleur en fonction de l'angle, on n'a pas besoin de
cette résolution : chaque image est réduite par moyenne de blocs (facteur 8 -> 690 x 1036) et gardée en
uint8 dans `<cache>/macro/reduit<f>/<sous_dossier>/<nom>.npy`.

    PYTHONPATH=src python -m nacre.macro.reduire --racine <...>/dataset_etudiants --cache ~/work/cache --planches reports/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import charger_tableau


def lire_tiff(chemin) -> np.ndarray:
    import tifffile

    img = tifffile.imread(str(chemin))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    return img[..., :3]


def reduire(img: np.ndarray, f: int) -> np.ndarray:
    """Moyenne par blocs f x f (pas d'interpolation, pas de repliement)."""
    h, w = img.shape[0] // f, img.shape[1] // f
    bloc = img[: h * f, : w * f].reshape(h, f, w, f, -1).astype(np.float32).mean(axis=(1, 3))
    if np.issubdtype(img.dtype, np.integer) and img.dtype != np.uint8:
        bloc = bloc * (255.0 / np.iinfo(img.dtype).max)
    return bloc.round().clip(0, 255).astype(np.uint8)


def chemin_reduit(cache: Path, f: int, sous_dossier: str, nom_image: str) -> Path:
    return Path(cache) / "macro" / f"reduit{f}" / sous_dossier / (Path(nom_image).stem + ".npy")


def _une(racine: Path, cache: Path, f: int, chemin: str, sous_dossier: str, nom_image: str) -> str:
    sortie = chemin_reduit(cache, f, sous_dossier, nom_image)
    if sortie.exists():
        return ""
    try:
        petit = reduire(lire_tiff(racine / chemin), f)
    except Exception as e:  # une image illisible ne doit pas arrêter le lot
        return f"{chemin} : {type(e).__name__}: {e}"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    np.save(sortie, petit)
    return ""


def images_macro(racine: Path) -> pd.DataFrame:
    df = charger_tableau(racine)
    return df[df["dossier"] == "macro"].reset_index(drop=True)


def reduire_tout(racine: Path, cache: Path, f: int = 8, n_jobs: int = 6) -> list[str]:
    from joblib import Parallel, delayed

    m = images_macro(racine)
    erreurs = Parallel(n_jobs=n_jobs, verbose=1)(
        delayed(_une)(Path(racine), Path(cache), f, r.chemin, r.sous_dossier, r.nom_image) for r in m.itertuples())
    return [e for e in erreurs if e]


def planche(m: pd.DataFrame, cache: Path, f: int, sortie: Path, largeur: int = 260) -> None:
    """Un coquillage : une colonne par angle, 3 lignes = pose courte, médiane, longue."""
    from PIL import Image, ImageDraw

    # Seules les images réduites présentes sont montrées (une image illisible n'empêche pas la planche).
    m = m[[chemin_reduit(cache, f, r.sous_dossier, r.nom_image).exists() for r in m.itertuples()]]
    angles = sorted(m["angle_illumination"].dropna().unique())
    cases = []
    for a in angles:
        sous = m[m["angle_illumination"] == a].sort_values("vitesse_obturation_s")
        cases.append([sous.iloc[i] for i in (0, len(sous) // 2, len(sous) - 1)])
    ex = np.load(chemin_reduit(cache, f, cases[0][0]['sous_dossier'], cases[0][0]['nom_image']))
    hauteur = int(round(largeur * ex.shape[0] / ex.shape[1]))
    toile = Image.new("RGB", (largeur * len(angles), (hauteur + 14) * 3), "white")
    dessin = ImageDraw.Draw(toile)
    for j, col in enumerate(cases):
        for i, r in enumerate(col):
            img = Image.fromarray(np.load(chemin_reduit(cache, f, r['sous_dossier'], r['nom_image']))).resize((largeur, hauteur))
            toile.paste(img, (j * largeur, i * (hauteur + 14) + 14))
            dessin.text((j * largeur + 3, i * (hauteur + 14) + 1),
                        f"{int(r['angle_illumination'])} deg  {r.get('vitesse_obturation_(s)', '')} s  f/{r['ouverture']}", fill="black")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    toile.save(sortie, quality=80)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--facteur", type=int, default=8)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--planches", type=Path, default=None, help="dossier où écrire une planche-contact par coquillage")
    p.add_argument("--prefixe", default="macro_planche")
    a = p.parse_args()
    erreurs = reduire_tout(a.racine, a.cache, a.facteur, a.jobs)
    print(f"{len(erreurs)} erreurs", *erreurs[:10], sep="\n")
    if erreurs and a.planches:
        a.planches.mkdir(parents=True, exist_ok=True)
        (a.planches / f"{a.prefixe}_erreurs.txt").write_text(chr(10).join(erreurs) + chr(10), encoding="utf-8")
    if a.planches:
        m = images_macro(a.racine)
        for sd, sous in m.groupby("sous_dossier"):
            planche(sous, a.cache, a.facteur, a.planches / f"{a.prefixe}_{sd}.jpg")
            print("planche", sd, flush=True)


if __name__ == "__main__":
    main()
