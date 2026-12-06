"""T01 : chargeur commun du tableau des images (CSV officiel) et table des coquillages.

Usage :
    from nacre.data import charger_tableau, table_individus
    df = charger_tableau("…/DataChallenge_Nacre/dataset_etudiants")   # une ligne par image
    ind = table_individus(df)                                          # une ligne par coquillage

    PYTHONPATH=src python -m nacre.data.tableau --racine …/dataset_etudiants   # audit (T03)
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import pandas as pd

NIVEAUX = ["classe", "ordre", "famille", "genre", "espece"]
INCONNU = "Inconnu"
_VIDES = {"", "nan", "none", "inconnu", "inconnue", "unknown", "na", "n/a", "?", "-"}


def trouver_tableau(racine: str | Path) -> Path:
    """Tableau des images dans `racine` : dataset_nacre_*.csv (zip officiel), sinon Dataset_nacre.xlsx."""
    racine = Path(racine)
    candidats = sorted(racine.glob("dataset_nacre*.csv")) + sorted(racine.glob("Dataset_nacre*.xlsx"))
    if not candidats:
        raise FileNotFoundError(f"Aucun dataset_nacre*.csv ni Dataset_nacre*.xlsx dans {racine}")
    return candidats[0]


def _fraction(v) -> float:
    """« 1/250 » -> 0.004 ; « 2 » -> 2.0 ; vide -> NaN."""
    s = str(v).strip().replace(",", ".")
    if s.lower() in _VIDES:
        return float("nan")
    try:
        return float(Fraction(s)) if "/" in s else float(s)
    except (ValueError, ZeroDivisionError):
        return float("nan")


def charger_tableau(racine: str | Path) -> pd.DataFrame:
    """Une ligne par image. Ajoute `id_ind`, `chemin` (relatif à racine), `vitesse_obturation_s` (float).

    Les niveaux taxonomiques absents (jeu de test) ne sont pas créés. Valeurs vides ou « inconnu » -> « Inconnu ».
    """
    racine = Path(racine)
    tableau = trouver_tableau(racine)
    if tableau.suffix == ".csv":
        df = pd.read_csv(tableau, sep=None, engine="python", dtype=str)
    else:
        df = pd.read_excel(tableau, sheet_name=0, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    for c in ("lot", "individu"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    df["id_ind"] = df["lot"].astype(str) + "_" + df["individu"].astype(str)
    for n in NIVEAUX:
        if n in df.columns:
            df[n] = df[n].where(~df[n].str.lower().isin(_VIDES), INCONNU)
    if "espece" in df.columns and "genre" in df.columns:
        # Le tableau ne donne que l'épithète : « margaritifera » désigne Pinctada margaritifera ET
        # Margaritifera margaritifera. On reconstruit le binôme pour ne pas les confondre.
        connue = (df["espece"] != INCONNU) & (df["genre"] != INCONNU)
        df["espece"] = (df["genre"] + " " + df["espece"]).where(connue, df["espece"])
    df["dossier"] = df["dossier"].str.lower()
    rel = [Path(d) / s / n for d, s, n in zip(df["dossier"], df["sous_dossier"], df["nom_image"])]
    # Anciens jeux : images sous Images/.
    prefixe = Path("Images") if rel and not (racine / rel[0]).exists() and (racine / "Images" / rel[0]).exists() else Path()
    df["chemin"] = [(prefixe / r).as_posix() for r in rel]
    if "vitesse_obturation_(s)" in df.columns:
        df["vitesse_obturation_s"] = df["vitesse_obturation_(s)"].map(_fraction)
    if "angle_illumination" in df.columns:
        df["angle_illumination"] = pd.to_numeric(df["angle_illumination"], errors="coerce")
    return df


def table_individus(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par coquillage : id_ind, lot, individu, niveaux taxonomiques, nombre d'images micro et macro.

    Lève une erreur si un coquillage porte deux labels différents à un même niveau.
    """
    niveaux = [n for n in NIVEAUX if n in df.columns]
    if niveaux:
        nb = df.groupby("id_ind")[niveaux].nunique()
        fautifs = nb[(nb > 1).any(axis=1)]
        if len(fautifs):
            raise ValueError(f"Labels différents pour un même coquillage :\n{fautifs}")
    ind = df.groupby("id_ind", sort=False)[["lot", "individu"] + niveaux].first()
    for d in ("micro", "macro"):
        ind[f"n_{d}"] = df[df["dossier"] == d].groupby("id_ind").size().reindex(ind.index).fillna(0).astype(int)
    return ind.reset_index().sort_values(["lot", "individu"]).reset_index(drop=True)


def controles(df: pd.DataFrame, racine: str | Path | None = None) -> dict:
    """Contrôles de cohérence (T03). Renvoie un dict de constats ; rien n'est corrigé."""
    constats: dict = {}
    niveaux = [n for n in NIVEAUX if n in df.columns]
    # Un taxon enfant rattaché à deux parents (ex. un genre dans deux familles).
    for parent, enfant in zip(niveaux[:-1], niveaux[1:]):
        connus = df[df[enfant] != INCONNU]
        nb = connus.groupby(enfant)[parent].nunique()
        if (nb > 1).any():
            constats[f"{enfant}_avec_plusieurs_{parent}"] = nb[nb > 1].index.tolist()
    # Niveau connu sous un niveau inconnu (trou dans le chemin).
    for parent, enfant in zip(niveaux[:-1], niveaux[1:]):
        trou = df[(df[parent] == INCONNU) & (df[enfant] != INCONNU)]["id_ind"].unique().tolist()
        if trou:
            constats[f"{enfant}_connu_mais_{parent}_inconnu"] = trou
    doublons = df[df.duplicated("chemin", keep=False)]["chemin"].unique().tolist()
    if doublons:
        constats["chemins_en_double"] = doublons[:20]
    if racine is not None:
        racine = Path(racine)
        listes = set(df["chemin"])
        absents = sorted(c for c in listes if not (racine / c).exists())
        sur_disque = {p.relative_to(racine).as_posix() for d in ("micro", "macro", "Images")
                      for p in (racine / d).rglob("*") if p.is_file() and p.suffix.lower() in (".tif", ".tiff")}
        constats["images_listees_absentes"] = absents[:20]
        constats["n_images_listees_absentes"] = len(absents)
        non_listees = sorted(sur_disque - listes)
        constats["images_non_listees"] = non_listees[:20]
        constats["n_images_non_listees"] = len(non_listees)
    return constats


def audit(racine: str | Path) -> str:
    """Texte d'audit : effectifs par modalité, lot et taxon, constats de cohérence."""
    df = charger_tableau(racine)
    ind = table_individus(df)
    niveaux = [n for n in NIVEAUX if n in df.columns]
    out = [f"# Audit de {Path(racine).name} : {len(df)} images, {len(ind)} coquillages", ""]
    for d in ("micro", "macro"):
        sous = ind[ind[f"n_{d}"] > 0]
        out.append(f"## {d} : {int(sous[f'n_{d}'].sum())} images, {len(sous)} coquillages, lots {sorted(int(v) for v in sous['lot'].unique())}")
        out.append(f"images par coquillage : min {sous[f'n_{d}'].min()}, médiane {sous[f'n_{d}'].median():.0f}, max {sous[f'n_{d}'].max()}")
        if d == "micro" and "grossissement" in df.columns:
            out.append(f"par grossissement : {df[df['dossier'] == d]['grossissement'].value_counts().to_dict()}")
        for n in niveaux:
            g = sous.groupby(n).agg(coquillages=("id_ind", "size"), lots=("lot", lambda s: sorted({int(v) for v in s})))
            out.append(f"- {n} : " + " ; ".join(f"{k} {r.coquillages} {r.lots}" for k, r in g.iterrows()))
        if niveaux:
            chemins = sous.groupby(niveaux).agg(n=("id_ind", "size"), lots=("lot", lambda s: sorted({int(v) for v in s})),
                                               ids=("id_ind", lambda s: " ".join(s)))
            out.append("chemins taxonomiques complets :")
            out += [f"  {' / '.join(k)} : {r.n} coquillage(s), lots {r.lots} ({r.ids})" for k, r in chemins.iterrows()]
        out.append("")
    out.append("## Constats de cohérence")
    c = controles(df, racine)
    out += [f"- {k} : {v}" for k, v in c.items()] or ["- aucun"]
    return "\n".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--sortie", type=Path, default=None, help="fichier texte où écrire l'audit")
    a = p.parse_args()
    texte = audit(a.racine)
    print(texte)
    if a.sortie:
        a.sortie.parent.mkdir(parents=True, exist_ok=True)
        a.sortie.write_text(texte + "\n", encoding="utf-8")
