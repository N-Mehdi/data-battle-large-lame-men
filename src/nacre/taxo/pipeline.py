"""Pipeline final : entraîner une fois, puis identifier de nouvelles images SANS réentraîner.

1. Entraîner et sauver le modèle (une fois, là où sont les données d'entraînement et leur cache) :

    PYTHONPATH=src python -m nacre.taxo.pipeline entrainer --train <...>/dataset_etudiants --cache-train <cache> \
        --macro reports/macro_couleur_angle.csv --sortie modeles/nacre_micro.joblib

2. Identifier de nouvelles images (aucun réentraînement ; seule la description des images est calculée) :

    PYTHONPATH=src python -m nacre.taxo.pipeline predire --modele modeles/nacre_micro.joblib \
        --racine <...>/dataset_jury --cache <cache du jeu> --sortie reports/predictions_jury.csv
    # ou, sans tableau : un sous-dossier par coquillage, des images .tif dedans
    PYTHONPATH=src python -m nacre.taxo.pipeline predire --modele modeles/nacre_micro.joblib \
        --dossier <images> --cache <cache du jeu> --sortie reports/predictions_nouvelles.csv

Le fichier modèle contient : un classifieur par niveau (standardisation + régression logistique, entraînés sur tous
les coquillages étiquetés), les scores de calibrage conformes (prédictions hors-pli, par lot quand c'est évaluable),
les seuils d'arrêt, les vecteurs moyens des coquillages de référence (plus proches voisins) et la règle de
réflectance (seuil d'iridescence). Il ne contient aucune image.

Sorties de `predire` : <sortie>.csv (un coquillage par ligne, comme `nacre.micro.predire`), <sortie>_probas.csv,
et la réponse finale avec ensembles conformes dans <sortie remplacé par « reponse »>.csv. Un cache par jeu d'images :
si le cache existe déjà dans --cache, il est relu tel quel.
"""

from __future__ import annotations

import argparse
import math
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.data import INCONNU, NIVEAUX, charger_tableau, table_individus
from nacre.eval import evaluer
from nacre.eval.conforme import ALPHAS, quantile_conforme, scores

from .hierarchie import SEUIL_NOUVEAU, ModeleHierarchique, nouveaute
from .reponse import _taxon, regle_macro, repondre

SPEC = "dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous"
SANS_MACRO = dict(seuil=float("inf"), ordres_faibles=[], references_fortes={}, references_faibles={})


def lire_reglage(spec: str) -> dict:
    """« dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous » -> extracteur et réglages du cache."""
    extracteur, variante, mode = spec.split(":")
    m = re.fullmatch("tile([0-9]+)-r([0-9]+)-n([0-9]+)-(.+)", variante)
    return dict(extracteur=extracteur, taille=int(m.group(1)), reduction=int(m.group(2)), max_tuiles=int(m.group(3)),
                sortie=m.group(4), mode=mode)


def lister_dossier(dossier: Path) -> pd.DataFrame:
    """Images sans tableau : un sous-dossier par coquillage (son nom sert d'identifiant), des .tif dedans."""
    lignes = []
    for f in sorted(p for p in Path(dossier).rglob("*") if p.suffix.lower() in (".tif", ".tiff")):
        rel = f.relative_to(dossier)
        i = rel.parts[0] if len(rel.parts) > 1 else Path(dossier).name
        g = re.search("200x[0-9]+", f.name)
        lignes.append(dict(nom_image=f.name, lot=0, individu=i, id_ind=str(i), piece="", dossier="micro",
                           grossissement=g.group(0) if g else "inconnu", chemin=str(rel)))
    if not lignes:
        raise FileNotFoundError(f"Aucune image .tif sous {dossier}")
    return pd.DataFrame(lignes)


def ensembles(probas: pd.DataFrame, calibrage: dict, alpha: float, alphas: dict | None = None) -> pd.DataFrame:
    """Ensembles conformes par coquillage et par niveau, à partir des scores de calibrage du modèle."""
    lignes, defaut = [], alpha
    for niveau, cal in calibrage.items():
        alpha = (alphas or {}).get(niveau, defaut)  # garantie propre au niveau (classe plus stricte)
        q = quantile_conforme(cal["scores"], alpha)
        for i, bloc in probas[probas["niveau"] == niveau].groupby("id_ind", sort=False):
            ens = bloc[1 - bloc["proba"] <= q + 1e-12].sort_values("proba", ascending=False)
            lignes.append(dict(id_ind=i, niveau=niveau, alpha=alpha, unite="coquillage",
                               seuil_proba=round(1 - q, 4) if np.isfinite(q) else 0.0,
                               ensemble=" | ".join(f"{t} ({v:.2f})" for t, v in zip(ens["taxon"], ens["proba"])),
                               taille=len(ens), n_taxons=len(bloc)))
    return pd.DataFrame(lignes)


def _seuil_lisible(q: float, alpha: float) -> str:
    """Seuil de probabilité pour être gardé dans l'ensemble conforme ; « non calibrable » s'il faudrait plus de coquillages."""
    return f"p >= {1 - q:.3f} à {1 - alpha:.0%}" if math.isfinite(q) else f"non calibrable à {1 - alpha:.0%}"


def entrainer(a) -> None:
    import joblib
    import sklearn

    from nacre.micro.experiences import charger_spec, par_coquillage
    from nacre.micro.predire import seuil_fiable

    ind = table_individus(charger_tableau(a.train))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache_train, a.spec)
    meta_fit, X_fit, X_eval, options = meta, X, X, {}
    if a.durci:
        # Modèle durci : appris aussi sur des copies assombries, éclaircies, teintées et floutées des images étiquetées
        # (caches `<extracteur>-<réglage>`). Le calibrage hors-pli suit la même règle : dans chaque pli, seules les
        # images des autres lots sont copiées, et le coquillage tenu à l'écart est jugé sur ses images d'origine.
        from functools import partial

        from nacre.micro.fusion import aligner
        from nacre.micro.pistes import PERTURBATIONS, Augmente
        from nacre.taxo.stabilite import empiler

        e_, v_, m_ = a.spec.split(":")
        meta, X_eval, tailles = aligner([(meta, X)] + [charger_spec(a.cache_train, f"{e_}-{q}:{v_}:{m_}") for q in PERTURBATIONS])
        X = X_eval[:, : tailles[0]]
        meta_fit, X_fit = empiler(meta, X_eval, tailles[0])
        options = dict(classifieur=partial(Augmente, tailles[0]))
    seuils, calibrage, lignes = {}, {}, []
    for niveau in NIVEAUX:
        for split in ("lot", "ind"):
            try:
                res = evaluer(meta, X_eval, ind, niveau, split, n_boot=0, n_jobs=a.jobs, **options)
            except ValueError:
                continue
            seuils[niveau], _ = seuil_fiable(res.preds)
            e = res.preds[res.preds["evalue"]]
            calibrage[niveau] = dict(split=split, scores=[round(float(s), 6) for s in sorted(scores(e))],
                                     bal_acc=round(float(res.bal_acc), 4), classes=list(res.classes_evaluees))
            lignes.append(f"{niveau} : calibrage hors-pli par {split}, {len(e)} coquillages, bal_acc {res.bal_acc:.2f}, "
                          + ", ".join(_seuil_lisible(quantile_conforme(calibrage[niveau]['scores'], al), al) for al in ALPHAS))
            break
    modele = ModeleHierarchique(seuils=seuils, min_ind=a.min_ind).fit(meta_fit, X_fit, ind)
    parents = {}
    for k, niveau in enumerate(NIVEAUX[1:], 1):
        for t, sous in ind[ind[niveau].astype(str) != INCONNU].groupby(niveau):
            parents[(niveau, t)] = sous[NIVEAUX[k - 1]].iloc[0]
    regle = dict(SANS_MACRO)
    if a.macro and a.macro.exists():
        regle = {k: v for k, v in regle_macro(pd.read_csv(a.macro, dtype={"id_ind": str})).items() if k != "iridescence"}
    ref_meta, ref_X = par_coquillage(meta, X)
    paquet = dict(spec=a.spec, durci=bool(a.durci), modele=modele, calibrage=calibrage, parents=parents, regle_macro=regle,
                  ref_meta=ref_meta, ref_X=ref_X, ref_ind=ind[["id_ind", "lot"] + list(NIVEAUX)].reset_index(drop=True),
                  versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__))
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquet, a.sortie, compress=3)
    fiche = dict(spec=a.spec, durci=bool(a.durci), reglage=lire_reglage(a.spec), n_coquillages=int(ind["id_ind"].nunique()), n_lignes=int(len(X_fit)),
                 niveaux={n: dict(taxons=[str(c) for c in m.classes_], split_calibrage=calibrage[n]["split"],
                                  n_calibrage=len(calibrage[n]["scores"]),
                                  seuils_proba={f"{1 - al:.0%}": round(1 - quantile_conforme(calibrage[n]["scores"], al), 4)
                                                if np.isfinite(quantile_conforme(calibrage[n]["scores"], al)) else 0.0
                                                for al in ALPHAS})
                          for n, m in modele.modeles_.items()},
                 regle_macro=regle, versions=paquet["versions"])
    a.sortie.with_suffix(".json").write_text(json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8")
    print(chr(10).join(lignes))
    print(f"MODELE_ECRIT {a.sortie} ({a.sortie.stat().st_size / 1e3:.0f} ko), fiche {a.sortie.with_suffix('.json')}")


def predire(a) -> None:
    import joblib

    from nacre.micro.cache_dinov2 import lister_images_micro
    from nacre.micro.experiences import charger_spec
    from nacre.micro.features import calculer_cache

    paquet = joblib.load(a.modele)
    r = lire_reglage(paquet["spec"])
    if (a.racine is None) == (a.dossier is None):
        raise SystemExit("Donner --racine (jeu avec tableau) ou --dossier (un sous-dossier par coquillage), pas les deux.")
    images = lister_images_micro(a.racine) if a.racine else lister_dossier(a.dossier)
    print(f"{len(images)} images micro, {images['id_ind'].nunique()} coquillages ; description : {paquet['spec']}")
    calculer_cache(images, racine_images=a.racine or a.dossier, dossier_cache=a.cache, taille=r["taille"],
                   max_tuiles=r["max_tuiles"], reduction=r["reduction"], extracteur=r["extracteur"], device=a.device)
    meta, X = charger_spec(a.cache, paquet["spec"])
    modele = paquet["modele"]
    pred = modele.predict(meta, X)
    # Jeu avec tableau : l'identifiant « lot_individu » donne le lot ; un voisin du même lot ne compte pas pour le rang de nouveauté.
    lots_new = {i: int(i.split("_")[0]) for i in meta["id_ind"].astype(str).unique() if re.fullmatch(r"\d+_\d+", i)} if a.racine else None
    pred = pred.merge(nouveaute(paquet["ref_meta"], paquet["ref_X"], paquet["ref_ind"], meta, X, lots_new=lots_new), on="id_ind")
    pred.insert(1, "n_images", pred["id_ind"].map(meta.groupby("id_ind").size()))
    probas = pd.concat([pr.rename_axis("id_ind").reset_index().melt("id_ind", var_name="taxon", value_name="proba").assign(niveau=n)
                        for n, pr in modele.probas(meta, X).items()])[["id_ind", "niveau", "taxon", "proba"]].round(4)
    regle = dict(paquet["regle_macro"], iridescence={})
    source_macro = "absente"
    if a.macro and a.macro.exists():  # indices déjà calculés, donnés dans un tableau
        m = pd.read_csv(a.macro, dtype={"id_ind": str}).groupby("id_ind")["iridescence"].first().round(2)
        regle["iridescence"] = {i: float(v) for i, v in m.items() if i in set(pred["id_ind"])}
        source_macro = f"lue dans {a.macro}"
    elif a.racine and not a.sans_macro:  # sinon : calculés à partir des images macro du jeu, s'il en a
        from nacre.macro.iridescence import iridescences

        regle["iridescence"], illisibles = iridescences(a.racine, a.cache, set(pred["id_ind"].astype(str)))
        if illisibles:
            print(f"Macro : {len(illisibles)} image(s) ou coquillage(s) illisible(s) : " + " ; ".join(illisibles[:5]))
        if regle["iridescence"]:
            source_macro = "calculée sur les images macro de " + ", ".join(sorted(regle["iridescence"]))
    ens = ensembles(probas, paquet["calibrage"], a.alpha, {"classe": a.alpha_classe})
    # La réponse s'arrête au niveau --jusqu-a (genre par défaut) : l'espèce est apprise sur un seul lot par espèce, non revendiquée.
    ens = ens[ens["niveau"].isin(NIVEAUX[: NIVEAUX.index(a.jusqu_a) + 1])]
    # Catégorie « taxon_rare » retirée (décision de l'équipe, 6 déc.) : un niveau sans taxon retenu passe par le monde clos ou s'arrête.
    par_coq = {i: {n: list(zip(g["taxon"], g["proba"])) for n, g in b.groupby("niveau")} for i, b in probas.groupby("id_ind")}
    fiches = [repondre(i, bloc, paquet["parents"], regle, monde_clos=a.monde_clos,
                       probas=par_coq.get(i, {}))
              for i, bloc in ens.groupby("id_ind", sort=False)]
    rang = pred.set_index("id_ind")["rang_nouveaute"]
    lignes = []
    for f in fiches:
        # « Nouveau taxon possible » : le coquillage est plus isolé que 90 % de la référence, ou un niveau ne garde aucun taxon connu.
        motifs = [f"isolé (rang {rang[f['id_ind']]:.2f})"] if rang[f["id_ind"]] <= SEUIL_NOUVEAU else []
        motifs += [f"aucun taxon connu ne convient ({n})" for n, d in f["niveaux"].items() if d["decision"] == "aucun taxon connu ne convient"]
        ligne = dict(id_ind=f["id_ind"], reponse_micro=f["reponse_micro"], iridescence=f["iridescence"],
                     effet_macro=f["effet_macro"], reponse=f["reponse"], niveau_atteint=f["niveau_atteint"], hesite_entre=f["hesite_entre"],
                     nouveau_taxon="sans objet : jeu sans taxon nouveau (organisateurs)" if a.monde_clos
                     else "possible : " + " ; ".join(motifs) if motifs else "non signalé")
        for n, d in f["niveaux"].items():
            ligne[n] = d["decision"] + " : " + " | ".join(_taxon(t, p) for t, p in d["ensemble"])
        lignes.append(ligne)
    reponse = pd.DataFrame(lignes)
    # Le fichier de prédictions porte d'abord la réponse finale (ensembles conformes, puis réflectance si elle existe) ;
    # l'ancienne lecture par seuils d'arrêt reste à côté, sous un nom qui ne prête pas à confusion.
    pred = pred.rename(columns={"reponse": "reponse_seuils", "niveau_atteint": "niveau_seuils"})
    final = reponse.set_index("id_ind")
    pred.insert(2, "reponse_finale", pred["id_ind"].map(final["reponse"]))
    pred.insert(3, "niveau_final", pred["id_ind"].map(final["niveau_atteint"]))
    pred.insert(4, "effet_macro", pred["id_ind"].map(final["effet_macro"]))
    if a.coquillage:
        pred, reponse = pred[pred["id_ind"].isin(a.coquillage)], reponse[reponse["id_ind"].isin(a.coquillage)]
    else:  # on n'écrit les fichiers que pour le jeu complet
        a.sortie.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(a.sortie, index=False)
        probas.to_csv(a.sortie.with_name(a.sortie.stem + "_probas.csv"), index=False)
        f_rep = a.sortie.with_name(a.sortie.stem.replace("predictions", "reponse") + ("" if "predictions" in a.sortie.stem else "_reponse") + ".csv")
        reponse.to_csv(f_rep, index=False)
        a.sortie.with_suffix(".txt").write_text(
            f"features : {paquet['spec']}" + chr(10) + f"modèle relu sans réentraînement : {a.modele}" + chr(10)
            + "classifieur : standardisation + régression logistique C=1, un par niveau" + chr(10)
            + chr(10).join(f"{n} : seuil d'arrêt {s:.2f}" for n, s in modele.seuils.items()) + chr(10), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    cols = ["id_ind", "n_images"] + [c for n in NIVEAUX for c in (n, f"{n}_proba") if c in pred.columns] + ["sim_plus_proche", "sim_hors_lot", "rang_nouveaute", "plus_proches"]
    print(pred[cols].to_string(index=False))
    print(f"Réponse finale (garantie {1 - a.alpha_classe:.0%} à la classe, {1 - a.alpha:.0%} ensuite, arrêt : {a.jusqu_a}, réflectance {source_macro if regle['iridescence'] else 'absente'}) :")
    print(reponse.to_string(index=False))
    if not a.coquillage:
        print(f"PREDICTIONS_ECRITES {a.sortie} ; {f_rep}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="commande", required=True)
    e = sp.add_parser("entrainer", help="entraîne sur tout le jeu étiqueté et sauve le modèle")
    e.add_argument("--train", type=Path, required=True)
    e.add_argument("--cache-train", type=Path, required=True)
    e.add_argument("--spec", default=SPEC)
    e.add_argument("--macro", type=Path, default=Path("reports/macro_couleur_angle.csv"))
    e.add_argument("--sortie", type=Path, default=Path("modeles/nacre_micro.joblib"))
    e.add_argument("--jobs", type=int, default=7)
    e.add_argument("--min-ind", type=int, default=3, help="un taxon est appris à partir de ce nombre de coquillages (balayage : nacre.taxo.min_ind)")
    e.add_argument("--durci", action="store_true", help="apprend aussi sur des copies assombries, éclaircies, teintées et floutées (caches <extracteur>-<réglage>)")
    q = sp.add_parser("predire", help="identifie de nouvelles images avec un modèle sauvé, sans réentraîner")
    q.add_argument("--modele", type=Path, default=Path("modeles/nacre_micro.joblib"))
    q.add_argument("--racine", type=Path, default=None, help="jeu avec tableau (dataset_jury)")
    q.add_argument("--dossier", type=Path, default=None, help="images sans tableau : un sous-dossier par coquillage")
    q.add_argument("--cache", type=Path, required=True, help="cache des descriptions de CE jeu d'images")
    q.add_argument("--macro", type=Path, default=None,
                   help="CSV d'indices d'iridescence déjà calculés (colonnes id_ind, iridescence) ; sans cette option, "
                        "ils sont calculés sur les images macro du jeu (--racine), s'il en a")
    q.add_argument("--sans-macro", action="store_true", help="ne pas utiliser les images macro : réponse micro seule")
    q.add_argument("--alpha", type=float, default=0.25, help="1 - garantie des ensembles conformes, niveaux sous la classe")
    q.add_argument("--alpha-classe", type=float, default=0.10, help="1 - garantie à la classe (plus stricte : une erreur y fausse toute la suite)")
    q.add_argument("--jusqu-a", default="genre", choices=list(NIVEAUX), help="dernier niveau rendu dans la réponse")
    q.add_argument("--coquillage", nargs="*", default=[], help="n'afficher que ces coquillages (démo), sans écrire de fichier")
    q.add_argument("--monde-clos", action="store_true",
                   help="le jeu ne contient aucun taxon nouveau (jeu du jury, dit par les organisateurs) : déduire par élimination, pas d'alerte")
    q.add_argument("--device", default=None)
    q.add_argument("--sortie", type=Path, default=Path("reports/predictions_jury.csv"))
    a = p.parse_args()
    {"entrainer": entrainer, "predire": predire}[a.commande](a)


if __name__ == "__main__":
    main()
