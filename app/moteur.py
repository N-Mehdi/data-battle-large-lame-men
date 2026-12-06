"""Moteur de l'interface : inventaire d'un dossier, description des images, identification.

Réutilise le pipeline du dépôt (`nacre.taxo.pipeline`, `nacre.taxo.reponse`) sans rien réentraîner :
le modèle est relu depuis un fichier .joblib, les descriptions DINOv2 sont mises en cache par coquillage.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEPOT = Path(__file__).resolve().parents[1]
if str(DEPOT / "src") not in sys.path:
    sys.path.insert(0, str(DEPOT / "src"))

from nacre.data import INCONNU, NIVEAUX, charger_tableau  # noqa: E402
from nacre.taxo.hierarchie import nouveaute  # noqa: E402
from nacre.taxo.pipeline import ensembles, lire_reglage, lister_dossier  # noqa: E402
from nacre.taxo.reponse import ORDRE_HALIOTIS, repondre  # noqa: E402

TRAVAIL = DEPOT.parent / "app_travail"  # hors du dépôt : caches et dossiers déposés
# Échelle de radiance commune fixée par l'équipe sur les coquillages macro de référence (journal « macro-couleur »).
ECHELLE_MACRO = 0.002548
FACTEUR_MACRO = 8


# ----------------------------------------------------------------------------------------------- modèles
def lister_modeles() -> list[Path]:
    dossiers = [DEPOT / "modeles", DEPOT.parent / "modeles_locaux"]
    return [p for d in dossiers if d.exists() for p in sorted(d.glob("*.joblib"))]


def charger_modele(chemin: Path) -> dict:
    import joblib

    return joblib.load(chemin)


def arbre_connu(paquet: dict) -> dict[str, dict[str, str | None]]:
    """niveau -> {taxon: parent}, pour tous les taxons du tableau d'apprentissage (appris ou non)."""
    arbre: dict[str, dict[str, str | None]] = {n: {} for n in NIVEAUX}
    for (niveau, taxon), parent in paquet["parents"].items():
        if str(taxon) != INCONNU and str(parent) != INCONNU:
            arbre[niveau][str(taxon)] = str(parent)
    for classe in sorted(set(arbre["ordre"].values()) | set(map(str, appris(paquet).get("classe", [])))):
        arbre["classe"][classe] = None
    return arbre


def appris(paquet: dict) -> dict[str, list[str]]:
    return {n: [str(c) for c in m.classes_] for n, m in paquet["modele"].modeles_.items()}


# ----------------------------------------------------------------------------------------------- données
def inventaire(racine: Path) -> tuple[pd.DataFrame, bool]:
    """Une ligne par image (micro et macro) avec `present` ; le booléen dit si un tableau .csv a été trouvé."""
    racine = Path(racine)
    try:
        df, avec_tableau = charger_tableau(racine), True
    except Exception:
        df, avec_tableau = lister_dossier(racine), False
    df = df.copy()
    df["id_ind"] = df["id_ind"].astype(str)
    df["present"] = [(racine / c).exists() for c in df["chemin"]]
    return df, avec_tableau


def resume_coquillages(images: pd.DataFrame, racine: Path, spec: str) -> pd.DataFrame:
    lignes = []
    for i, sous in images.groupby("id_ind", sort=False):
        mi, ma = sous[sous["dossier"] == "micro"], sous[sous["dossier"] == "macro"]
        lignes.append({
            "Coquillage": i,
            "Images micro": int(mi["present"].sum()),
            "Grossissements": ", ".join(sorted(mi["grossissement"].dropna().astype(str).unique(), key=lambda g: (len(g), g))) if "grossissement" in mi else "",
            "Images macro": int(ma["present"].sum()),
            "Fichiers manquants": int((~sous["present"]).sum()),
            "Déjà décrit": cache_pret(racine, i, spec),
        })
    return pd.DataFrame(lignes)


def cle_jeu(racine: Path) -> str:
    return hashlib.sha1(str(Path(racine).resolve()).encode()).hexdigest()[:12]


def dossier_cache(racine: Path, id_ind: str) -> Path:
    return TRAVAIL / "cache" / cle_jeu(racine) / re.sub(r"[^\w.-]", "_", str(id_ind))


def _fichier_features(cache: Path, spec: str) -> Path:
    extracteur, variante, _ = spec.split(":")
    return cache / "micro" / f"{extracteur}__{variante}.parquet"


def cache_pret(racine: Path, id_ind: str, spec: str) -> bool:
    return _fichier_features(dossier_cache(racine, id_ind), spec).exists()


# ----------------------------------------------------------------------------------------------- description micro
class _Suivi(io.TextIOBase):
    """Lit les lignes « n/N images » imprimées par le calcul et les transmet à l'interface."""

    def __init__(self, rappel):
        self.rappel = rappel

    def write(self, s: str) -> int:
        m = re.search(r"(\d+)/(\d+) images", s)
        if m and self.rappel:
            self.rappel(int(m.group(1)), int(m.group(2)))
        return len(s)


def creer_extracteur(spec: str):
    from nacre.micro.features import creer_extracteur as _creer

    return _creer(lire_reglage(spec)["extracteur"], None)


def decrire_micro(images: pd.DataFrame, racine: Path, id_ind: str, spec: str, ext, rappel=None) -> dict:
    """Descriptions DINOv2 des images micro d'un coquillage (rien n'est recalculé si le cache existe)."""
    from nacre.micro.features import calculer_cache

    r = lire_reglage(spec)
    sous = images[(images["id_ind"] == id_ind) & (images["dossier"] == "micro") & images["present"]]
    if sous.empty:
        raise ValueError(f"{id_ind} : aucune image micro lisible")
    cache = dossier_cache(racine, id_ind)
    with contextlib.redirect_stdout(_Suivi(rappel)):
        calculer_cache(sous, racine_images=racine, dossier_cache=cache, taille=r["taille"], max_tuiles=r["max_tuiles"],
                       reduction=r["reduction"], extracteur=r["extracteur"], ext=ext)
    return {"n_images": len(sous)}


def charger_descriptions(racine: Path, ids: list[str], spec: str) -> tuple[pd.DataFrame, np.ndarray]:
    from nacre.micro.experiences import charger_spec

    metas, Xs = [], []
    for i in ids:
        meta, X = charger_spec(dossier_cache(racine, i), spec)
        metas.append(meta.assign(id_ind=meta["id_ind"].astype(str)))
        Xs.append(np.asarray(X))
    return pd.concat(metas, ignore_index=True), np.concatenate(Xs)


# ----------------------------------------------------------------------------------------------- macro
def iridescence_macro(images: pd.DataFrame, racine: Path, id_ind: str, rappel=None) -> dict | None:
    """Indice d'iridescence d'un coquillage à partir de ses images macro (même chaîne que le dépôt)."""
    from nacre.macro import couleur_angle as ca
    from nacre.macro.reduire import _une

    sous = images[(images["id_ind"] == id_ind) & (images["dossier"] == "macro") & images["present"]]
    requis = {"angle_illumination", "vitesse_obturation_s", "ouverture"}
    if sous.empty or not requis <= set(sous.columns):
        return None
    cache = dossier_cache(racine, id_ind)
    erreurs = []
    for k, r in enumerate(sous.itertuples(), 1):
        e = _une(Path(racine), cache, FACTEUR_MACRO, r.chemin, r.sous_dossier, r.nom_image)
        if e:
            erreurs.append(e)
        if rappel:
            rappel(k, len(sous))
    ca.ECHELLE = ECHELLE_MACRO
    df, _, _, angles = ca.traiter_coquillage(sous, cache, FACTEUR_MACRO)
    return {"iridescence": round(float(df["iridescence"].iloc[0]), 2), "n_angles": len(angles), "n_images": len(sous),
            "illisibles": erreurs, "courbe": df[["angle_illumination", "L_moy", "chroma_moy", "a_moy", "b_moy"]]}


# ----------------------------------------------------------------------------------------------- identification
def identifier(paquet: dict, meta: pd.DataFrame, X: np.ndarray, iridescences: dict[str, float], alpha_classe: float = 0.10,
               alpha: float = 0.25, jusqu_a: str = "genre", monde_clos: bool = True) -> dict[str, dict]:
    """Par coquillage : probabilités à chaque niveau, seuils conformes, décision et indicateurs de ressemblance."""
    modele = paquet["modele"]
    P = modele.probas(meta, X)
    probas = pd.concat([pr.rename_axis("id_ind").reset_index().melt("id_ind", var_name="taxon", value_name="proba").assign(niveau=n)
                        for n, pr in P.items()])[["id_ind", "niveau", "taxon", "proba"]].round(4)
    ens_tous = ensembles(probas, paquet["calibrage"], alpha, {"classe": alpha_classe})
    rendus = NIVEAUX[: NIVEAUX.index(jusqu_a) + 1]
    ens = ens_tous[ens_tous["niveau"].isin(rendus)]
    ids = [str(i) for i in meta["id_ind"].drop_duplicates()]
    lots_new = {i: int(i.split("_")[0]) for i in ids if re.fullmatch(r"\d+_\d+", i)} or None
    voisins = nouveaute(paquet["ref_meta"], paquet["ref_X"], paquet["ref_ind"], meta, X, lots_new=lots_new).set_index("id_ind")
    regle = dict(paquet["regle_macro"], iridescence={i: v for i, v in iridescences.items() if v is not None})
    n_images = meta.groupby("id_ind").size()
    seuils = {(r.id_ind, r.niveau): (float(r.seuil_proba), float(r.alpha)) for r in ens_tous.itertuples()}
    sortie = {}
    for i, bloc in ens.groupby("id_ind", sort=False):
        par_niveau = {n: sorted(((str(t), float(p)) for t, p in zip(g["taxon"], g["proba"])), key=lambda x: -x[1])
                      for n, g in probas[probas["id_ind"] == i].groupby("niveau")}
        fiche = repondre(i, bloc, paquet["parents"], regle, monde_clos=monde_clos, probas=par_niveau)
        niveaux = {}
        for n in NIVEAUX:
            d = fiche["niveaux"].get(n)
            seuil, a_n = seuils.get((i, n), (None, None))
            retires = _retires(d["note"]) if d else []
            niveaux[n] = {
                "probas": par_niveau.get(n, []),
                "appris": n in P,
                "rendu": n in rendus,
                "seuil": seuil,
                "garantie": None if a_n is None else 1 - a_n,
                "decision": d["decision"] if d else ("non appris" if n not in P else "non rendu"),
                "retenus": [t for t, _ in d["ensemble"]] if d else [],
                "note": d["note"] if d else "",
                "ecartes_macro": retires,
            }
        v = voisins.loc[i]
        sortie[str(i)] = {
            "id_ind": str(i), "reponse": fiche["reponse"], "reponse_micro": fiche["reponse_micro"], "niveau_atteint": fiche["niveau_atteint"],
            "hesite_entre": fiche["hesite_entre"], "effet_macro": fiche["effet_macro"], "iridescence": fiche["iridescence"],
            "seuil_macro": regle.get("seuil"), "niveaux": niveaux, "n_images": int(n_images.get(i, 0)),
            "sim_plus_proche": float(v["sim_plus_proche"]), "sim_hors_lot": float(v["sim_hors_lot"]),
            "rang_nouveaute": float(v["rang_nouveaute"]), "plus_proches": str(v["plus_proches"]),
        }
    return sortie


def _retires(note: str) -> list[str]:
    m = re.search(r"retire (.+)$", note or "")
    return [t.strip() for t in m.group(1).split(",")] if m else []


def chemin_reponse(r: dict) -> list[str]:
    return [] if r["reponse"] == "indéterminé" else r["reponse"].split(" > ")


def tableau_resume(resultats: dict[str, dict]) -> pd.DataFrame:
    lignes = []
    for i, r in resultats.items():
        ligne = {"Coquillage": i, "Réponse": r["reponse"], "Niveau atteint": r["niveau_atteint"] or "aucun"}
        for n in NIVEAUX:
            d = r["niveaux"][n]
            ligne[n.capitalize()] = f"{d['probas'][0][0]} ({d['probas'][0][1]:.2f})" if d["probas"] else "non appris"
            ligne[f"Décision {n}"] = d["decision"]
        ligne.update({"Hésite entre": r["hesite_entre"], "Macro": r["effet_macro"], "Iridescence": r["iridescence"],
                      "Images micro": r["n_images"], "Ressemblance hors lot": r["sim_hors_lot"], "Rang de nouveauté": r["rang_nouveaute"],
                      "Plus proches voisins": r["plus_proches"]})
        lignes.append(ligne)
    return pd.DataFrame(lignes)


__all__ = ["DEPOT", "TRAVAIL", "NIVEAUX", "ORDRE_HALIOTIS", "lister_modeles", "charger_modele", "arbre_connu", "appris", "inventaire",
           "resume_coquillages", "cache_pret", "creer_extracteur", "decrire_micro", "charger_descriptions", "iridescence_macro",
           "identifier", "chemin_reponse", "tableau_resume"]
