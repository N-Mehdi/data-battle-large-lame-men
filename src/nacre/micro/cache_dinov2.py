"""T04 / T09 : cache des features des tuiles micro (DINOv2-reg par défaut, autres extracteurs avec --extracteur).

Usage (depuis la racine du dépôt) :
    PYTHONPATH=src python -m nacre.micro.cache_dinov2 --limite 5          # essai rapide
    PYTHONPATH=src python -m nacre.micro.cache_dinov2                     # tout
    PYTHONPATH=src python -m nacre.micro.cache_dinov2 --symetries          # moyenne sur les 8 symétries (x8 temps)
    PYTHONPATH=src python -m nacre.micro.cache_dinov2 --racine <...>/dataset_jury --cache cache/jury   # test caché (sans labels)

Sous Anaconda/Windows, si `import torch` plante (OpenMP), définir KMP_DUPLICATE_LIB_OK=TRUE.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .features import MODELE_DEFAUT, calculer_cache


def trouver_tableau(racine: Path) -> Path:
    """Tableau des images dans `racine` : dataset_nacre_*.csv (zip officiel), sinon Dataset_nacre.xlsx."""
    candidats = sorted(racine.glob("dataset_nacre*.csv")) + sorted(racine.glob("Dataset_nacre*.xlsx"))
    if not candidats:
        raise FileNotFoundError(f"Aucun dataset_nacre*.csv ni Dataset_nacre*.xlsx dans {racine}")
    return candidats[0]


def lister_images_micro(racine: Path) -> pd.DataFrame:
    """Une ligne par image micro, avec les colonnes attendues par calculer_cache.

    racine : dossier qui contient le tableau et les dossiers d'images, par ex.
    `DataChallenge_Nacre/dataset_etudiants` (entraînement) ou `DataChallenge_Nacre/dataset_jury` (test, sans labels).
    Utilise le chargeur commun de data-juge (T01) s'il existe ; sinon une lecture minimale du tableau,
    à remplacer dès que T01 est livré.
    """
    try:
        from nacre.data import charger_tableau  # type: ignore[attr-defined]

        df = charger_tableau(racine)
    except ImportError:
        tableau = trouver_tableau(racine)
        df = pd.read_csv(tableau) if tableau.suffix == ".csv" else pd.read_excel(tableau, sheet_name=0)
        df.columns = [str(c).strip() for c in df.columns]
        df["id_ind"] = df["lot"].astype(str) + "_" + df["individu"].astype(str)
    if "chemin" not in df.columns:
        # Chemin officiel : dossier/sous_dossier/nom_image ; anciens jeux : Images/dossier/...
        rel = [Path(str(d)) / str(s) / str(n) for d, s, n in zip(df["dossier"], df["sous_dossier"], df["nom_image"])]
        prefixe = Path("Images") if rel and not (racine / rel[0]).exists() and (racine / "Images" / rel[0]).exists() else Path()
        df["chemin"] = [str(prefixe / r) for r in rel]
    micro = df[df["dossier"].astype(str).str.strip().str.lower() == "micro"].copy()
    if micro.empty:
        raise ValueError(f"Aucune image micro trouvée ; valeurs de `dossier` : {df['dossier'].unique()[:10]}")
    return micro


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, default=Path("data/DataChallenge_Nacre/dataset_etudiants"),
                   help="dossier du tableau et des images (dataset_etudiants, ou dataset_jury pour le test)")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--modele", default=MODELE_DEFAUT)
    p.add_argument("--extracteur", default="dinov2reg-b",
                   help="nom court : dinov2reg-s/b/l, dinov3-s/b/l (jeton HF), bioclip2, texture, convnextv2-b ; "
                        "ou dinov2reg-b-couches, dinov2reg-b-gris, -grisnorm, -sombre, -clair, -teinte, -flou")
    p.add_argument("--taille", type=int, default=224)
    p.add_argument("--max-tuiles", type=int, default=16, help="tuiles max par image (0 = toutes)")
    p.add_argument("--reduction", type=int, default=1, help="sous-échantillonnage avant découpage")
    p.add_argument("--symetries", action="store_true", help="moyenne sur les 8 rotations/symétries")
    p.add_argument("--lot", type=int, default=32, help="taille de lot GPU/CPU")
    p.add_argument("--device", default=None)
    p.add_argument("--limite", type=int, default=None, help="n premières images seulement (essai)")
    p.add_argument("--maxi", type=float, default=None,
                   help="valeur du blanc commune à tout le jeu (ex. 4095 si 12 bits en uint16) ; défaut : max du type")
    p.add_argument("--forcer", action="store_true", help="recalculer même si le cache existe")
    a = p.parse_args()

    images = lister_images_micro(a.racine)
    print(f"{len(images)} images micro, {images['id_ind'].nunique()} coquillages")
    calculer_cache(
        images,
        racine_images=a.racine,
        dossier_cache=a.cache,
        modele=a.modele,
        taille=a.taille,
        max_tuiles=a.max_tuiles,
        reduction=a.reduction,
        symetries=a.symetries,
        lot_max=a.lot,
        device=a.device,
        forcer=a.forcer or bool(a.limite),  # un essai se recalcule toujours (écrit sous cache/essai/)
        limite=a.limite,
        maxi=a.maxi,
        extracteur=a.extracteur,
    )


if __name__ == "__main__":
    main()
