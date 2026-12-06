"""Indice d'iridescence des coquillages d'un jeu, calculé à partir de ses images macro (réflectance).

Même chaîne que `nacre.macro.reduire` puis `nacre.macro.couleur_angle`, appliquée coquillage par coquillage à un jeu
à identifier. Sert à `nacre.taxo.pipeline predire` et à l'interface : la règle macro du modèle compare cet indice
à son seuil pour retirer des ordres.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nacre.data import charger_tableau

# Échelle de radiance commune fixée par l'équipe sur les coquillages macro de référence (journal « macro-couleur »).
ECHELLE = 0.002548
FACTEUR = 8  # réduction des images avant mesure
REQUIS = {"angle_illumination", "vitesse_obturation_s", "ouverture"}


def iridescences(racine: Path, cache: Path, ids: set[str] | None = None) -> tuple[dict[str, float], list[str]]:
    """(indice par coquillage, images illisibles) pour les coquillages du jeu `racine` qui ont des images macro.

    `cache` reçoit les images réduites (calculées une fois). `ids` restreint aux coquillages donnés.
    Un jeu sans tableau, sans dossier macro ou sans les colonnes d'éclairage rend un dictionnaire vide.
    """
    from nacre.macro import couleur_angle as ca
    from nacre.macro.reduire import _une

    racine, cache = Path(racine), Path(cache)
    try:
        df = charger_tableau(racine)
    except Exception:
        return {}, []
    df = df[df["dossier"] == "macro"].copy()
    if df.empty or not REQUIS <= set(df.columns):
        return {}, []
    df["id_ind"] = df["id_ind"].astype(str)
    df = df[[(racine / c).exists() for c in df["chemin"]]]
    indices, illisibles = {}, []
    for i, sous in df.groupby("id_ind", sort=False):
        if ids is not None and i not in ids:
            continue
        for r in sous.itertuples():
            e = _une(racine, cache, FACTEUR, r.chemin, r.sous_dossier, r.nom_image)
            if e:
                illisibles.append(e)
        ca.ECHELLE = ECHELLE
        try:
            mesures, _, _, _ = ca.traiter_coquillage(sous, cache, FACTEUR)
        except Exception as e:  # un coquillage dont la macro est inexploitable ne doit pas arrêter les autres
            illisibles.append(f"{i} : {type(e).__name__}: {e}")
            continue
        indices[i] = round(float(mesures["iridescence"].iloc[0]), 2)
    return indices, illisibles
