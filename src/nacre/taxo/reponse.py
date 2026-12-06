"""Réponse finale par coquillage du jury : micro (ensembles conformes) puis réflectance macro quand elle existe.

    PYTHONPATH=src python -m nacre.taxo.reponse

Lecture, de haut en bas (classe -> espèce) :
1. à chaque niveau, l'ensemble conforme (90 % à la classe, 75 % ensuite ; `nacre.eval.conforme`) : un seul taxon = tranché ; plusieurs = hésitation ;
2. la macro, si le coquillage a des images de réflectance, corrige l'ensemble des ORDRES par une règle physique :
   l'indice d'iridescence (déplacement de la couleur avec l'angle d'éclairage) sépare les Haliotis de référence
   (20_5 : fort) des autres coquillages de référence (faible). Seuil = moyenne géométrique des deux groupes,
   calculé sans 20_3 (ses images micro sont dans le jeu du jury : il sert de contrôle).
   - iridescence forte : on retire les ordres dont les références macro sont peu iridescentes ;
   - iridescence faible : on retire l'ordre des Haliotis (Lepetellida).
   Si plus aucun ordre ne reste, la réponse s'arrête à la classe : « aucun ordre connu ne convient ».
   Mode « monde clos » (`monde_clos=True`, jeu dont on sait qu'il ne contient aucun taxon nouveau) : on prend alors les
   taxons connus du niveau qui descendent du taxon retenu au-dessus et que la macro n'écarte pas ; un seul = « déduit par
   élimination » (hors garantie conforme, on ne descend pas plus bas) ; plusieurs = hésitation.
3. on ne descend que tant que le niveau est tranché et cohérent avec le niveau du dessus.
La règle macro repose sur 4 coquillages de référence d'un seul lot : elle est motivée par la physique
(interférences dans les couches de nacre), pas validée statistiquement.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

from nacre.data import INCONNU, NIVEAUX

ORDRE_HALIOTIS = "Lepetellida"


def _ensemble(texte) -> list[tuple[str, float]]:
    if not isinstance(texte, str) or not texte:
        return []
    return [(m.group(1).strip(), float(m.group(2))) for m in re.finditer(r"([^|]+?) \(([\d.]+)\)", texte)]


def regle_macro(macro: pd.DataFrame, controle: tuple[str, ...] = ("20_3",)) -> dict:
    """Seuil d'iridescence et ordres « peu iridescents », d'après les coquillages macro étiquetés (hors contrôle)."""
    par = macro.groupby("id_ind").agg(jeu=("jeu", "first"), iridescence=("iridescence", "first"), ordre=("ordre", "first"),
                                      genre=("genre", "first")).reset_index()
    ref = par[(par["jeu"] == "dataset_etudiants") & ~par["id_ind"].isin(controle)]
    forts = ref[ref["ordre"] == ORDRE_HALIOTIS]
    faibles = ref[ref["ordre"] != ORDRE_HALIOTIS]
    seuil = math.sqrt(forts["iridescence"].min() * faibles["iridescence"].max())
    return dict(seuil=round(seuil, 2), references_fortes=dict(zip(forts["id_ind"], forts["iridescence"].round(2))),
                references_faibles=dict(zip(faibles["id_ind"], faibles["iridescence"].round(2))),
                ordres_faibles=sorted(set(faibles["ordre"]) - {INCONNU}),
                iridescence=dict(zip(par["id_ind"], par["iridescence"].round(2))))


def _taxon(t: str, p) -> str:
    return f"{t} ({p:.2f})" if p is not None else t


RARE = "taxon_rare"  # catégorie non apprise : taxons de moins de 3 coquillages, proposés quand le classifieur ne garde rien


def repondre(i: str, ens: pd.DataFrame, parents: dict, regle: dict, monde_clos: bool = False, rares: dict | None = None,
             probas: dict | None = None) -> dict:
    """Fiche d'un coquillage : par niveau l'ensemble, la décision, et la réponse finale avec et sans macro.

    `rares` (niveau -> liste de (taxon rare, coquillage de référence, ressemblance), du plus proche au plus lointain) :
    quand un niveau ne garde aucun taxon appris et qu'un taxon rare existe sous le taxon retenu, la réponse du niveau
    est la catégorie RARE, avec ses candidats classés par ressemblance. Non apprise, jamais prioritaire sur un taxon gardé.
    `probas` (niveau -> liste de (taxon, probabilité)) : sert à dire, au premier niveau non tranché, entre quels taxons
    le modèle hésite et avec quelles probabilités (champ `hesite_entre`).
    """
    e = {n: _ensemble(t) for n, t in zip(ens["niveau"], ens["ensemble"])}
    n_taxons = dict(zip(ens["niveau"], ens["n_taxons"]))
    irid = regle["iridescence"].get(i)
    fiche = {"id_ind": i, "iridescence": irid, "niveaux": {}}

    def _rares(niveau: str, chemin: list[str], retires: list[str]) -> list[tuple[str, float]]:
        """Taxons rares de ce niveau sous le taxon retenu, non écartés par la réflectance : (taxon, ressemblance la plus forte)."""
        vus = {}
        for t, _, sim in (rares or {}).get(niveau, []):
            if t not in retires and (not chemin or parents.get((niveau, t)) == chemin[-1]):
                vus.setdefault(t, sim)
        return list(vus.items())

    def lire(avec_macro: bool) -> tuple[list[str], dict]:
        chemin, detail, ouvert = [], {}, True
        for k, niveau in enumerate(NIVEAUX):
            if niveau not in e:
                continue
            s, note, retires = list(e[niveau]), "", []
            if avec_macro and niveau == "ordre" and irid is not None:
                fort = irid >= regle["seuil"]
                retires = [t for t, _ in s if (t in regle["ordres_faibles"]) == fort and (fort or t == ORDRE_HALIOTIS)]
                s = [(t, p) for t, p in s if t not in retires]
                note = (f"macro : iridescence {irid:.1f} ({'forte' if fort else 'faible'}, seuil {regle['seuil']:.1f})".replace(".", ",")
                        + (f", retire {', '.join(retires)}" if retires else ", rien à retirer"))
            if k > 0 and chemin:  # cohérence : ne garder que les descendants du taxon retenu au-dessus
                s = [(t, p) for t, p in s if parents.get((niveau, t)) == chemin[-1]]
            complet = len(e[niveau]) == n_taxons[niveau] and n_taxons[niveau] > 1
            if not ouvert:
                decision = "non lu"
            elif complet:
                decision = "non calibrable"  # l'ensemble contient tous les taxons : trop peu de coquillages de calibration
            elif len(s) == 1:
                decision = "tranché"
                chemin.append(s[0][0])
            elif len(s) == 0 and _rares(niveau, chemin, retires):
                decision = "taxon rare"
                s = _rares(niveau, chemin, retires)
                chemin.append(RARE)
            elif len(s) == 0:
                decision = "aucun taxon connu ne convient"
                if monde_clos:  # le taxon est connu : il reste les descendants connus du taxon retenu, non écartés par la macro
                    restants = sorted(t for (n, t), parent in parents.items()
                                      if n == niveau and (not chemin or parent == chemin[-1]) and t not in retires)
                    s = [(t, None) for t in restants]
                    if len(restants) == 1:
                        decision = "déduit par élimination"
                        chemin.append(restants[0])
                    elif restants:
                        decision = "hésitation"
            else:
                decision = "hésitation"
            candidats = []
            if ouvert and decision not in ("tranché", "déduit par élimination", "taxon rare"):
                # premier niveau non tranché : les taxons encore possibles sous le taxon retenu, du plus probable au moins probable
                tous = [(t, pr) for t, pr in (probas or {}).get(niveau, [])
                        if t not in retires and (not chemin or parents.get((niveau, t)) == chemin[-1])]
                tous = sorted(tous or [(t, pr) for t, pr in s if pr is not None], key=lambda x: -x[1])
                candidats = [[t, round(float(pr), 2)] for k2, (t, pr) in enumerate(tous[:3]) if k2 < 2 or pr >= 0.05]
            ouvert = ouvert and decision == "tranché"
            detail[niveau] = dict(ensemble=[[t, p] for t, p in s], decision=decision, note=note, candidats=candidats)
        return chemin, detail

    chemin_micro, detail_micro = lire(False)
    chemin, detail = lire(True)
    fiche["reponse_micro"] = " > ".join(chemin_micro) or "indéterminé"
    fiche["reponse"] = " > ".join(chemin) or "indéterminé"
    fiche["niveau_atteint"] = [n for n in NIVEAUX if n in detail and detail[n]["decision"] in ("tranché", "déduit par élimination", "taxon rare")][-1:] or [""]
    fiche["niveau_atteint"] = fiche["niveau_atteint"][0]
    fiche["niveaux"], fiche["niveaux_micro"] = detail, detail_micro
    fiche["hesite_entre"] = next((f"{n} : " + " ou ".join(f"{t} ({pr:.2f})" for t, pr in d["candidats"])
                                 for n, d in detail.items() if d["candidats"]), "")
    fiche["effet_macro"] = ("pas d'image macro" if irid is None else
                            "confirme" if chemin == chemin_micro else
                            "précise" if len(chemin) > len(chemin_micro) else "contredit")
    return fiche


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rapports", type=Path, default=Path("reports"))
    p.add_argument("--monde-clos", action="store_true", help="le jeu ne contient aucun taxon nouveau : déduire par élimination")
    a = p.parse_args()
    r = a.rapports
    ens = pd.read_csv(r / "abstention_jury.csv", dtype={"id_ind": str})
    ind = pd.read_csv(r / "individus.csv", dtype={"id_ind": str})
    parents = {}
    for k, niveau in enumerate(NIVEAUX[1:], 1):
        for t, sous in ind[ind[niveau].astype(str) != INCONNU].groupby(niveau):
            parents[(niveau, t)] = sous[NIVEAUX[k - 1]].iloc[0]
    regle = regle_macro(pd.read_csv(r / "macro_couleur_angle.csv", dtype={"id_ind": str}))
    fiches = [repondre(i, bloc, parents, regle, monde_clos=a.monde_clos) for i, bloc in ens.groupby("id_ind", sort=False)]
    (r / "reponse_jury.json").write_text(json.dumps({"regle_macro": regle, "fiches": fiches}, ensure_ascii=False, indent=1), encoding="utf-8")
    lignes = []
    for f in fiches:
        ligne = dict(id_ind=f["id_ind"], reponse_micro=f["reponse_micro"], iridescence=f["iridescence"], effet_macro=f["effet_macro"],
                     reponse=f["reponse"], niveau_atteint=f["niveau_atteint"])
        for n, d in f["niveaux"].items():
            ligne[n] = d["decision"] + " : " + " | ".join(_taxon(t, p) for t, p in d["ensemble"])
        lignes.append(ligne)
    out = pd.DataFrame(lignes)
    out.to_csv(r / "reponse_jury.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(json.dumps({k: v for k, v in regle.items() if k != "iridescence"}, ensure_ascii=False))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
