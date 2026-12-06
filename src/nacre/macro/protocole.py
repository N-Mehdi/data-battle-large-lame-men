"""Question 3 : quelles images de réflectance faut-il acquérir ? Angles et poses comparés sur l'indice d'iridescence.

Pour chaque protocole réduit (un sous-ensemble d'angles et une façon de traiter les poses), l'indice d'iridescence
de chaque coquillage du lot 20 est recalculé comme le ferait un atelier qui n'aurait acquis que ces images :
masque de la pièce, échelle commune et indice ne voient que les images du protocole.

Critère, fixé avant de regarder (DECISIONS) : rapport de séparation = indice de l'ormeau de référence (20_5) divisé
par le plus fort indice des nacres ternes d'apprentissage (20_1, 20_2, 20_4). 20_3 et 20_6 ne servent que de
contrôle : on note de quel côté du seuil du protocole (moyenne géométrique, comme dans `nacre.taxo.reponse`) ils
tombent, sans s'en servir pour choisir. C'est une analyse sur 6 coquillages d'un seul lot, pas un score du juge.

Sorties : reports/macro_protocoles.csv (une ligne par protocole), reports/figures/macro_protocoles.png.

    PYTHONPATH=src python -m nacre.macro.protocole --racine <...>/dataset_etudiants <...>/dataset_jury --cache ~/work/cache ~/work/cache/jury
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.common import style

from .couleur_angle import indice_iridescence, lineaire_vers_lab, masque_piece, radiances_coquillage
from .reduire import images_macro

IRISEE, TERNES, CONTROLES = "20_5", ["20_1", "20_2", "20_4"], ["20_3", "20_6"]
POSES = ["toutes", "courte", "mediane", "longue"]


def jeux_angles(angles: list[float]) -> dict[str, list[float]]:
    a = [float(x) for x in angles]
    plage = lambda lo, hi: [x for x in a if lo <= x <= hi]
    jeux = {
        "0 à 90° (tous)": a, "20 à 70°": plage(20, 70), "30 à 60°": plage(30, 60), "40 et 50°": plage(40, 50),
        "0 à 30°": plage(0, 30), "60 à 90°": plage(60, 90), "30 et 60°": [30.0, 60.0], "0 et 90°": [0.0, 90.0],
        "0, 30, 60, 90°": [0.0, 30.0, 60.0, 90.0], "20, 50, 80°": [20.0, 50.0, 80.0],
    }
    for x, y in zip(a[:-1], a[1:]):
        jeux[f"pas {x:.0f}–{y:.0f}°"] = [x, y]
    return {k: v for k, v in jeux.items() if all(x in a for x in v)}


def indices_protocole(R: dict[str, np.ndarray], angles: dict[str, list], garde: list[float]) -> dict[str, float]:
    """R : {id_ind: radiance (A, H, W, 3)}. Masque, échelle commune et indice recalculés sur les seuls angles gardés."""
    sous = {i: r[[angles[i].index(x) for x in garde if x in angles[i]]] for i, r in R.items()}
    masques = {i: masque_piece(r) for i, r in sous.items()}
    hauts = [np.percentile(r[:, masques[i]].max(axis=-1), 99.5) for i, r in sous.items()]
    echelle = float(1.0 / np.median(hauts))
    return {i: indice_iridescence(lineaire_vers_lab(r * echelle), masques[i]) for i, r in sous.items()}


def resume(ind: dict[str, float]) -> dict:
    terne = max(ind[i] for i in TERNES)
    seuil = float(np.sqrt(ind[IRISEE] * terne))
    return {"rapport_separation": ind[IRISEE] / terne, "seuil": seuil,
            **{f"indice_{i}": v for i, v in sorted(ind.items())},
            **{f"controle_{i}": ("forte" if ind[i] >= seuil else "faible") for i in CONTROLES if i in ind}}


def figure(res: pd.DataFrame, sortie: Path) -> None:
    """À gauche, où est l'information (indice par pas de 10°, poses fusionnées) ; à droite, ce que garde un protocole réduit."""
    plt = style.appliquer()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1, 1.05]})
    pas = res[(res["poses"] == "toutes") & res["angles"].str.startswith("pas ")]
    ids = sorted(c[7:] for c in res.columns if c.startswith("indice_"))
    role = lambda i: "ormeau de référence" if i == IRISEE else ("contrôle" if i in CONTROLES else "nacre terne")
    x = np.arange(len(pas))
    for k, i in enumerate(ids):
        ax1.plot(x, pas[f"indice_{i}"], color=style.SERIE[k % 8], marker="o", markersize=4, label=f"{i} ({role(i)})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([n[4:] for n in pas["angles"]], rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("changement de couleur d'un angle au suivant")
    ax1.set_ylim(0, None)
    ax1.set_title("Où est l'information : indice par pas de 10°")
    ax1.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    groupes = res[~res["angles"].str.startswith("pas ")]
    noms = list(dict.fromkeys(groupes["angles"]))[::-1]
    y = {n: k for k, n in enumerate(noms)}
    libelles = {"toutes": "toutes les poses (fusion)", "courte": "pose courte seule", "mediane": "pose médiane seule",
                "longue": "pose longue seule"}
    for k, poses in enumerate(POSES):
        g = groupes[groupes["poses"] == poses]
        ax2.scatter(g["rapport_separation"], [y[n] + (1.5 - k) * 0.17 for n in g["angles"]], s=36, color=style.SERIE[k],
                    label=libelles[poses], zorder=3, edgecolor=style.SURFACE, linewidth=0.8)
    ax2.axvline(1, color=style.ENCRE2, linewidth=1, linestyle=(0, (3, 3)))
    ax2.annotate("1 = confondus", (1, len(noms) - 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8, color=style.ENCRE2)
    ax2.set_xlim(0, None)
    ax2.set_yticks(range(len(noms)))
    images = groupes[groupes["poses"] == "toutes"].set_index("angles")["images_par_coquillage"]
    ax2.set_yticklabels([f"{n}  ·  {images[n]:.0f} images" for n in noms], fontsize=9)
    ax2.set_xlabel("rapport de séparation : ormeau de référence / plus irisée des nacres ternes")
    ax2.set_title("Ce que garde un protocole réduit")
    ax2.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.17), columnspacing=1.0, handletextpad=0.3)
    fig.suptitle("Réflectance : quels angles, quelles poses ? (6 coquillages du lot 20 : analyse, pas un score)", x=0.01, ha="left",
                 fontsize=12, weight="bold")
    fig.text(0.99, 0.012, "nombre d'images : avec toutes les poses ; une seule pose = une image par angle", ha="right", fontsize=8,
             color=style.ENCRE2)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, nargs="+", required=True)
    p.add_argument("--cache", type=Path, nargs="+", required=True)
    p.add_argument("--facteur", type=int, default=8)
    p.add_argument("--figures", type=Path, default=Path("reports/figures"))
    p.add_argument("--sortie", type=Path, default=Path("reports/macro_protocoles.csv"))
    p.add_argument("--figure-seule", action="store_true", help="refaire la figure à partir du CSV déjà écrit")
    a = p.parse_args()
    if a.figure_seule:
        figure(pd.read_csv(a.sortie), a.figures / "macro_protocoles.png")
        return

    lignes = []
    for poses in POSES:
        R, angles, n_images = {}, {}, {}
        for racine, cache in zip(a.racine, a.cache):
            for sd, sous in images_macro(racine).groupby("sous_dossier"):
                i = str(sous["id_ind"].iloc[0])
                R[i], ang, _, lisibles = radiances_coquillage(sous, cache, a.facteur, poses)
                angles[i] = [float(x) for x in ang]
                n_images[i] = lisibles.groupby("angle_illumination").size().to_dict()
        for nom, garde in jeux_angles(angles[IRISEE]).items():
            ind = indices_protocole(R, angles, garde)
            n = np.mean([sum((n_images[i].get(x, 0) if poses == "toutes" else 1) for x in garde) for i in R])
            lignes.append({"angles": nom, "n_angles": len(garde), "poses": poses, "images_par_coquillage": round(float(n), 1),
                           **resume(ind)})
            print(lignes[-1], flush=True)
    res = pd.DataFrame(lignes)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(a.sortie, index=False)

    figure(res, a.figures / "macro_protocoles.png")
    print("PROTOCOLES_ECRITS", a.sortie, flush=True)


if __name__ == "__main__":
    main()
