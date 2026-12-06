"""Figures des pistes de la nuit du 4 au 5 décembre, même direction artistique que l'exploration (fond perle, filet irisé).

    PYTHONPATH=src python -m nacre.eval.figures_nuit [nom ...]     (lit memory/RESULTS.md et reports/preds, écrit reports/figures/nuit_*.png)

Aucun chiffre n'est calculé ici : tout vient des lignes de RESULTS (juge commun) et des prédictions qu'il a enregistrées.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .figures_explo import (BORD, ENCRE, ENCRE2, ENCRE3, FIGURES, FOND, GRILLE, NEUTRE, PX, _plt, couleur, filet, pt, teinte)

ROSE, SARCELLE = "#B8436F", "#0F7B83"  # les deux pôles de la carte de ressemblance : sous / au-dessus de la référence
REF_F = "dinov2reg-b tile224-r1-n16-mid-meanpatch xtous"
PERLE = "#F1EEE7"
ID_REF = {"classe": "R54", "ordre": "R56"}  # la référence : une ligne par image, logreg C=1, un lot tenu à l'écart


def resultats() -> pd.DataFrame:
    lignes = []
    for l in Path("memory/RESULTS.md").read_text(encoding="utf-8").splitlines():
        if not l.startswith("| R"):
            continue
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        m = re.match(r"([\d.]+) \[([\d.]+)–([\d.]+)\]", c[9]) if len(c) >= 13 else None
        if m:
            lignes.append(dict(id=c[0], features=c[4], classifieur=c[5], niveau=c[6], split=c[7], n=c[8],
                               bal=float(m[1]), bas=float(m[2]), haut=float(m[3]), note=c[12]))
    return pd.DataFrame(lignes)


def une(r: pd.DataFrame, niveau: str, features: str, classifieur: str = "logreg C=1", split: str = "lot", note: str = ""):
    """Dernière ligne de RESULTS qui correspond (features et classifieur : égalité, ou « contient » si terminé par *)."""
    def ok(col, v):
        return r[col].str.contains(v[:-1], regex=False) if v.endswith("*") else r[col] == v
    if features == REF_F and classifieur == "logreg C=1" and split == "lot" and not note:
        return r[r.id == ID_REF[niveau]].iloc[0]
    m = ok("features", features) & ok("classifieur", classifieur) & (r.niveau == niveau) & (r.split == split)
    if note:
        m &= r.note.str.contains(note, regex=False)
    return r[m].iloc[-1] if m.any() else None


def enregistrer(fig, nom: str) -> Path:
    chemin = FIGURES / f"nuit_{nom}.png"
    fig.savefig(chemin, dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("écrit", chemin)
    return chemin


def virgule(v: float, n: int = 2) -> str:
    return f"{v:.{n}f}".replace(".", ",")


# ------------------------------------------------------------------ 1. sonde des couches
def fig_couches():
    r = resultats()
    couches = {2: "dinov2reg-b-couches tile224-r1-n16-c02-meanpatch xtous", 4: "dinov2reg-b-couches tile224-r1-n16-c04-meanpatch xtous",
               6: REF_F, 8: "dinov2reg-b-couches tile224-r1-n16-c08-meanpatch xtous",
               10: "dinov2reg-b-couches tile224-r1-n16-c10-meanpatch xtous", 12: "dinov2reg-b tile224-r1-n16-meanpatch xtous"}
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    hasard = {"classe": 0.5, "ordre": 1 / 3}
    titres = {"classe": "Classe (2 taxons)", "ordre": "Ordre (3 taxons évaluables)"}
    for k, niveau in enumerate(("classe", "ordre")):
        ax = fig.add_axes([0.06 + k * 0.335, 0.17, 0.285, 0.66])
        pts = [(c, une(r, niveau, f)) for c, f in couches.items()]
        pts = [(c, x) for c, x in pts if x is not None]
        xs = [c for c, _ in pts]
        ax.fill_between(xs, [x.bas for _, x in pts], [x.haut for _, x in pts], color=PERLE, lw=0, zorder=1)
        ax.plot(xs, [x.bal for _, x in pts], "-", color=ENCRE, lw=2.5, zorder=3)
        for c, x in pts:
            ref = c == 6
            ax.plot([c], [x.bal], "o", ms=17 if ref else 12, color=SARCELLE if ref else ENCRE, mec=FOND, mew=2.5, zorder=4)
            ax.annotate(virgule(x.bal), (c, x.bal), xytext=(0, 17 if ref else 14), textcoords="offset points", ha="center",
                        fontsize=pt(17), fontweight="bold" if ref else "normal", color=ENCRE, zorder=5)
        ax.axhline(hasard[niveau], color=NEUTRE, lw=1.5, ls=(0, (4, 4)), zorder=2)
        ax.text(12.3, hasard[niveau] + 0.012, "hasard", ha="right", va="bottom", fontsize=pt(15), color=ENCRE3)
        ax.set_xlim(1.2, 12.8), ax.set_ylim(0.25, 1.06)
        ax.set_xticks(xs), ax.set_yticks([0.4, 0.6, 0.8, 1.0], ["0,4", "0,6", "0,8", "1"])
        ax.tick_params(labelsize=pt(16))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("couche du réseau dont on lit la description (sur 12)", fontsize=pt(17))
        if k == 0:
            ax.set_ylabel("score par coquillage,\nun lot entier tenu à l'écart", fontsize=pt(17))
        ax.set_title(titres[niveau], fontsize=pt(20), fontweight="bold", loc="left", pad=14, color=ENCRE)
    lx = fig.add_axes([0.75, 0.05, 0.245, 0.88])
    lx.set_xlim(0, 1), lx.set_ylim(1, 0), lx.set_axis_off()
    lx.plot([0.03], [0.11], "o", ms=15, color=SARCELLE, mec=FOND, mew=2)
    lx.text(0.10, 0.11, "couche 6 : la référence", fontsize=pt(18), va="center", fontweight="bold")
    lx.add_patch(plt.Rectangle((0.0, 0.185), 0.06, 0.05, color=PERLE, lw=0))
    lx.text(0.10, 0.21, "intervalle à 95 %", fontsize=pt(17), va="center", color=ENCRE2)
    y = 0.36
    lx.text(0, y, "Lecture", fontsize=pt(19), fontweight="bold", va="center")
    c2, c6 = une(r, "classe", couches[2]), une(r, "classe", couches[6])
    for t in ("Les premières couches voient des", "bords et des grains ; les dernières", "sont spécialisées pour reconnaître",
              "des objets de photos ordinaires.", "", f"Pour la classe, le milieu du réseau", f"fait le mieux : {virgule(c2.bal)} en couche 2,",
              f"{virgule(c6.bal)} en couche 6. Pour l'ordre,", "toutes les couches se valent."):
        y += 0.058
        lx.text(0, y, t, fontsize=pt(16.5), va="center", color=ENCRE2)
    return enregistrer(fig, "couches")


# ------------------------------------------------------------------ 2. anatomie des erreurs
def parents() -> pd.DataFrame:
    """Par coquillage : nombre d'AUTRES lots qui contiennent son ordre, et rang le plus fin partagé avec un autre lot."""
    ind = pd.read_csv(Path("reports") / "individus.csv", dtype={"id_ind": str})
    ind = ind[ind.n_micro > 0].replace("Inconnu", np.nan).reset_index(drop=True)
    rangs = ["classe", "ordre", "famille", "genre", "espece"]
    out = []
    for _, x in ind.iterrows():
        autres = ind[ind.lot != x.lot]
        fin, m = "aucun", np.ones(len(autres), bool)
        for n in rangs:
            if pd.isna(x[n]):
                break
            m = m & (autres[n] == x[n]).to_numpy()
            if not m.any():
                break
            fin = n
        out.append(dict(id_ind=x.id_ind, lot=x.lot, classe=x.classe, ordre=x.ordre, famille=x.famille, genre=x.genre, espece=x.espece,
                        lots_ordre=int(autres[autres.ordre == x.ordre].lot.nunique()), parent=fin))
    return pd.DataFrame(out)


def fig_erreurs():
    d = parents()
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    rng = np.random.default_rng(3)
    faux = []
    for k, (rid, niveau, titre) in enumerate((("R54", "classe", "Classe"), ("R56", "ordre", "Ordre"))):
        p = pd.read_csv(Path("reports") / "preds" / f"{rid}.csv", dtype={"id_ind": str})
        p = p[p.evalue].merge(d, on="id_ind")
        p["p_vrai"] = [x[f"p_{x.vrai}"] for _, x in p.iterrows()]
        ax = fig.add_axes([0.065 + k * 0.30, 0.17, 0.255, 0.66])
        valeurs = sorted(p.lots_ordre.unique())
        pos = {v: i for i, v in enumerate(valeurs)}
        for v in valeurs:
            g = p[p.lots_ordre == v].sort_values("p_vrai")
            dx = (np.arange(len(g)) % 5 - 2) * 0.115 if len(g) > 1 else [0]
            p_faux = g[g.vrai != g.predit].p_vrai.tolist()
            for (_, x), ddx in zip(g.iterrows(), dx):
                xx = pos[v] + ddx
                if x.vrai != x.predit:  # deux erreurs voisines : l'étiquette de la première part à gauche
                    gauche = any(0 < q - x.p_vrai < 0.06 for q in p_faux)
                    ax.plot([xx], [x.p_vrai], "o", ms=16, color=FOND, mec=couleur(x.ordre), mew=2.8, zorder=4)
                    ax.plot([xx], [x.p_vrai], "x", ms=7, color=ENCRE, mew=2.3, zorder=5)
                    ax.annotate(x.id_ind.replace("_", "·"), (xx, x.p_vrai), xytext=(-14 if gauche else 14, -1), textcoords="offset points",
                                ha="right" if gauche else "left", va="center", fontsize=pt(15.5), fontweight="bold", zorder=6)
                    faux.append((niveau, x))
                else:
                    ax.plot([xx], [x.p_vrai], "o", ms=14, color=couleur(x.ordre), mec=FOND, mew=2, zorder=3)
            n_f = int((g.vrai != g.predit).sum())
            ax.text(pos[v], 1.075, f"{n_f} erreur{'s' if n_f > 1 else ''} sur {len(g)}", ha="center", va="center", fontsize=pt(16),
                    color=ENCRE, fontweight="bold" if n_f else "normal")
        ax.set_xlim(-0.6, len(valeurs) - 0.4), ax.set_ylim(0, 1.14)
        ax.set_xticks(range(len(valeurs)), [("aucun" if v == 0 else f"{v} lot" + ("s" if v > 1 else "")) for v in valeurs])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0,5", "", "1"])
        ax.tick_params(labelsize=pt(17))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("autres lots qui contiennent le même ordre", fontsize=pt(17))
        if k == 0:
            ax.set_ylabel("probabilité donnée au bon taxon\n(son lot tenu à l'écart)", fontsize=pt(17))
        ax.set_title(titre, fontsize=pt(20), fontweight="bold", loc="left", pad=30, color=ENCRE)
    # tableau des erreurs
    lx = fig.add_axes([0.675, 0.04, 0.32, 0.90])
    lx.set_xlim(0, 1), lx.set_ylim(1, 0), lx.set_axis_off()
    lx.text(0, 0.075, f"Les {len(faux)} erreurs de la référence", fontsize=pt(19), fontweight="bold", va="center")
    raison = {"classe": "son ordre n'existe dans aucun autre lot", "ordre": "seul de sa famille ; lot 20, sombre et flou",
              "genre": "seul parent : un lot, d'une autre espèce", "famille": "seul parent : un lot d'un autre genre"}
    y = 0.10
    for niveau, x in faux:
        y += 0.155
        lx.plot([0.025], [y - 0.022], "o", ms=13, color=FOND, mec=couleur(x.ordre), mew=2.5)
        lx.plot([0.025], [y - 0.022], "x", ms=5.5, color=ENCRE, mew=2)
        lx.text(0.075, y - 0.022, x.id_ind.replace("_", "·"), fontsize=pt(17.5), fontweight="bold", va="center")
        lx.text(0.21, y - 0.022, f"{x.vrai}, lu {x.predit} ({virgule(x.proba_max)})".replace("Gasteropode", "Gastéropode"), fontsize=pt(16.5), va="center", color=ENCRE)
        cle = "classe" if x.lots_ordre == 0 else x.parent
        lx.text(0.21, y + 0.036, raison.get(cle, ""), fontsize=pt(15.5), va="center", color=ENCRE3)
    return enregistrer(fig, "erreurs")


# ------------------------------------------------------------------ 3. forêt des pistes
def foret(nom: str, lignes: list, titre_gauche: str):
    """lignes : (groupe, libellé, features, classifieur, note). Une rangée par piste, un panneau par niveau (un lot tenu à l'écart)."""
    r = resultats()
    refs = {n: une(r, n, REF_F) for n in ("classe", "ordre")}
    rangs = []
    for groupe, lib, f, c, note in lignes:
        x = {n: une(r, n, f, c, note=note) for n in ("classe", "ordre")}
        if any(v is not None for v in x.values()):
            rangs.append((groupe, lib, x))
    n = len(rangs)
    if not n:
        print("rien à tracer pour", nom)
        return None
    groupes = [g for g, _, _ in rangs]
    n_g = len(dict.fromkeys(groupes))
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    pas = min(34.0, (H - 92 - 100) / (n + 0.9 * n_g))
    ys, y, vu = [], 92.0, None
    for g, _, _ in rangs:
        if g != vu:
            y += 0.9 * pas
            vu = g
        y += pas
        ys.append(y)
    fond = fig.add_axes([0, 0, 1, 1])
    fond.set_xlim(0, L), fond.set_ylim(H, 0), fond.set_axis_off()
    fond.text(40, 52, titre_gauche, fontsize=pt(18), fontweight="bold", va="center")
    vu = None
    for (g, lib, x), yy in zip(rangs, ys):
        if g != vu:
            fond.text(40, yy - pas * 0.88, g.upper(), fontsize=pt(13.5), color=ENCRE3, va="center", fontweight="bold")
            vu = g
        fond.text(56, yy, lib, fontsize=pt(16.5), va="center", color=ENCRE)
    x0s = {"classe": 620, "ordre": 1140}
    larg = 400
    plus_bas = min([v.bas for _, _, x in rangs for v in x.values() if v is not None] + [0.62])
    gauche = np.floor(plus_bas * 10) / 10 - 0.03
    for niveau in ("classe", "ordre"):
        ref = refs[niveau]
        ax = fig.add_axes([x0s[niveau] / L, 0, larg / L, 1])
        ax.set_xlim(gauche, 1.02), ax.set_ylim(H, 0), ax.set_axis_off()
        haut, bas = 78, ys[-1] + pas * 0.75
        ax.add_patch(plt.Rectangle((ref.bas, haut), ref.haut - ref.bas, bas - haut, color=PERLE, lw=0, zorder=0.5))
        ax.plot([ref.bal, ref.bal], [haut, bas], color=ENCRE, lw=1.6, zorder=1)
        for t in [t for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if t > gauche]:
            ax.plot([t, t], [bas, bas + 6], color=BORD, lw=1.5)
            ax.text(t, bas + 22, virgule(t, 1) if t < 1 else "1", ha="center", va="center", fontsize=pt(14.5), color=ENCRE3)
        ax.text(gauche, 52, {"classe": "Classe", "ordre": "Ordre"}[niveau], fontsize=pt(18), fontweight="bold", va="center")
        ax.text(ref.bal, 66, f"référence {virgule(ref.bal)}", fontsize=pt(14.5), color=ENCRE2, va="center", ha="center")
        for (_, _, x), yy in zip(rangs, ys):
            v = x[niveau]
            if v is None:
                continue
            coul = ENCRE if abs(v.bal - ref.bal) < 0.005 else (ROSE if v.bal < ref.bal else SARCELLE)
            ax.plot([v.bas, v.haut], [yy, yy], color=coul, lw=2.2, solid_capstyle="round", zorder=2, alpha=0.55)
            ax.plot([v.bal], [yy], "o", ms=11, color=coul, mec=FOND, mew=2, zorder=3)
            fond.text(x0s[niveau] + larg + 14, yy, virgule(v.bal), fontsize=pt(16), va="center", color=ENCRE,
                      fontweight="normal" if coul == ENCRE else "bold")
            fond.text(x0s[niveau] + larg + 62, yy, v.id, fontsize=pt(12.5), va="center", color=ENCRE3)
    # légende en bas
    yb = H - 26
    for xk, coul, t in ((40, ENCRE, "égal à la référence"), (300, ROSE, "en dessous"), (470, SARCELLE, "au-dessus")):
        fond.plot([xk], [yb], "o", ms=10, color=coul, mec=FOND, mew=2)
        fond.text(xk + 16, yb, t, fontsize=pt(15), va="center", color=ENCRE2)
    fond.text(L - 20, yb, "score par coquillage, un lot entier tenu à l'écart ; trait : intervalle à 95 % ; bande : intervalle de la référence",
              fontsize=pt(14.5), va="center", ha="right", color=ENCRE3)
    return enregistrer(fig, nom)


def fig_pistes_classifieur():
    R = REF_F
    return foret("pistes_classifieur", [
        ("Poids des exemples", "chaque coquillage pèse autant", R, "logreg C=1, poids égaux par coquillage", ""),
        ("Poids des exemples", "chaque lot pèse autant", R, "logreg C=1, poids égaux par lot", ""),
        ("Effet de lot", "retrait de 2 directions de lot", R, "logreg C=1 après retrait de 2 directions de lot", ""),
        ("Effet de lot", "retrait de 5 directions de lot", R, "logreg C=1 après retrait de 5 directions de lot", ""),
        ("Effet de lot", "chaque lot recentré sur sa moyenne", R, "logreg C=1 après recentrage*", ""),
        ("Réunion des images", "moyenne géométrique", R, "logreg C=1, images réunies par moyenne géométrique", ""),
        ("Réunion des images", "médiane", R, "logreg C=1, images réunies par médiane", ""),
        ("Réunion des images", "vote des images", R, "logreg C=1, images réunies par vote des images", ""),
        ("Réunion des images", "une ligne par tuile", R, "logreg C=1, une ligne par tuile", ""),
        ("Hiérarchie", "taxon déduit du chemin complet", R, "taxon déduit du chemin complet*", ""),
        ("Hiérarchie", "ordre pondéré par la classe", R, "ordre pondéré par la classe*", ""),
        ("Choix automatique", "extracteur choisi dans chaque pli", "extracteur choisi-imbriqué xtous", "logreg C=1, extracteur choisi*", ""),
    ], "Ce qu'on change autour du même modèle")


def fig_durci():
    """Le modèle appris sur les seules images d'origine et le modèle « durci » (appris aussi sur des copies modifiées des
    images des autres lots), testés sur les mêmes images : d'origine, puis modifiées. Un lot entier tenu à l'écart."""
    r = resultats()
    M = "tile224-r1-n16-mid-meanpatch xtous"
    c_orig = "logreg C=1 appris sur les images d'origine, testé sur les images perturbées"
    c_tout = "logreg C=1 appris sur les images d'origine et leurs copies assombries, éclaircies, teintées et floutées"
    c_sauf = "logreg C=1 appris sur les images d'origine et leurs copies modifiées, sauf le réglage testé, testé sur les images perturbées"
    rangs = [("telles qu'elles sont", None), ("plus sombres (luminosité × 0,7)", "sombre"), ("plus claires (luminosité × 1,3)", "clair"),
             ("teinte décalée (rouge × 1,1, bleu × 0,9)", "teinte"), ("floutées (flou de 1,5 px)", "flou")]
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    fond = fig.add_axes([0, 0, 1, 1])
    fond.set_xlim(0, L), fond.set_ylim(H, 0), fond.set_axis_off()
    fond.text(40, 56, "Images de test", fontsize=pt(18), fontweight="bold", va="center")
    y0, pas = 150, 72
    for k, (lib, _) in enumerate(rangs):
        fond.text(56, y0 + k * pas, lib, fontsize=pt(17), va="center", color=ENCRE)
    x0s, larg, gauche = {"classe": 640, "ordre": 1150}, 380, 0.38
    comp = Path("reports") / "durci_comparaisons.csv"
    nets = set(pd.read_csv(comp).query("net").durci) if comp.exists() else set()
    for niveau in ("classe", "ordre"):
        ax = fig.add_axes([x0s[niveau] / L, 0, larg / L, 1])
        ax.set_xlim(gauche, 1.02), ax.set_ylim(H, 0), ax.set_axis_off()
        haut, bas = 104, y0 + (len(rangs) - 1) * pas + 44
        for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            ax.plot([t, t], [haut, bas], color=GRILLE, lw=1.5, zorder=0.5)
            ax.text(t, bas + 20, virgule(t, 1) if t < 1 else "1", ha="center", va="center", fontsize=pt(14.5), color=ENCRE3)
        ax.text(gauche, 56, {"classe": "Classe", "ordre": "Ordre"}[niveau], fontsize=pt(18), fontweight="bold", va="center")
        for k, (_, pert) in enumerate(rangs):
            yy = y0 + k * pas
            if pert is None:
                a, b, c = une(r, niveau, REF_F), une(r, niveau, REF_F, c_tout), None
            else:
                f = f"dinov2reg-b-{pert} {M}"
                a, b, c = une(r, niveau, f, c_orig), une(r, niveau, f, c_tout + ", testé sur les images perturbées"), une(r, niveau, f, c_sauf)
            if a is None or b is None:
                continue
            net = b.id in nets
            ax.plot([a.bal, b.bal], [yy, yy], color=SARCELLE if b.bal > a.bal else (ROSE if b.bal < a.bal else BORD), lw=5 if net else 2.5, alpha=0.9 if net else 0.5, solid_capstyle="round", zorder=2)
            if c is not None:
                ax.plot([c.bal], [yy], "D", ms=9, color=FOND, mec=SARCELLE, mew=2.2, zorder=3)
            egal = abs(a.bal - b.bal) < 0.005  # points confondus : le gris devient un anneau autour du point durci
            ax.plot([a.bal], [yy], "o", ms=21 if egal else 13, color=NEUTRE, mec=FOND, mew=2, zorder=4)
            ax.plot([b.bal], [yy], "o", ms=11 if egal else 13, color=SARCELLE, mec=FOND, mew=2, zorder=5)
            fond.text(x0s[niveau] + larg + 18, yy, f"{virgule(a.bal)} → {virgule(b.bal)}", fontsize=pt(16), va="center", color=ENCRE,
                      fontweight="bold" if net else "normal")
            fond.text(x0s[niveau] + larg + 18, yy + 24, f"{a.id}, {b.id}", fontsize=pt(12), va="center", color=ENCRE3)
    yb = H - 30
    fond.plot([52], [yb], "o", ms=12, color=NEUTRE, mec=FOND, mew=2)
    fond.text(70, yb, "modèle appris sur les images d'origine", fontsize=pt(15), va="center", color=ENCRE2)
    fond.plot([472], [yb], "o", ms=12, color=SARCELLE, mec=FOND, mew=2)
    fond.text(490, yb, "modèle durci : appris aussi sur des copies modifiées", fontsize=pt(15), va="center", color=ENCRE2)
    fond.plot([1010], [yb], "D", ms=8, color=FOND, mec=SARCELLE, mew=2.2)
    fond.text(1028, yb, "durci sans avoir vu ce réglage", fontsize=pt(15), va="center", color=ENCRE2)
    fond.text(L - 24, yb, "trait épais et gras : écart apparié net", fontsize=pt(15), va="center", ha="right", color=ENCRE2)
    return enregistrer(fig, "durci")


def fig_mise_au_point():
    """Ce que la netteté veut dire, en images : une tuile typique par coquillage à ×1500, rangée de la plus nette à la plus floue.
    Les tuiles viennent de l'exploration (reports/explo/tuiles), la netteté est la moyenne sur toutes les images ×1500 du coquillage."""
    from PIL import Image

    from .figures_explo import EXPLO, boite, toile

    g = "200x1500"
    im = pd.read_csv(EXPLO / "images.csv", dtype={"id_ind": str})
    net = im[im.grossissement == g].groupby(["jeu", "id_ind"]).nettete.mean()
    rangs = [("Gastéropodes qui ne sont|pas des ormeaux", "Trochida",
              [("etudiants", i) for i in ("7_1", "7_2", "12_1", "15_1", "19_1", "20_4")] + [("jury", "20_3")]),
             ("Ormeaux", "Lepetellida", [("etudiants", i) for i in ("3_1", "3_2", "13_1", "17_1", "18_1", "20_5")])]
    T, gap, xg, y0, pas = 172, 12, 318, 72, 254
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    lo, hi = -3.35, -2.0
    ax.text(xg, 44, "le plus net", fontsize=pt(16), color=ENCRE3, va="center")
    ax.text(xg + 7 * T + 6 * gap, 44, "le moins net", fontsize=pt(16), color=ENCRE3, va="center", ha="right")
    ax.annotate("", (xg + 7 * T + 6 * gap - 120, 44), (xg + 110, 44), arrowprops=dict(arrowstyle="->", color=BORD, lw=2))
    for k, (titre, ordre, ids) in enumerate(rangs):
        y = y0 + k * pas
        ax.plot([44], [y + 24], "o", ms=13, color=couleur(ordre))
        for n, t in enumerate(titre.split("|")):
            ax.text(64, y + 24 + n * 30, t, fontsize=pt(19), fontweight="bold", va="center", color=ENCRE)
        ax.text(44, y + T - 8, "une tuile typique par" + chr(10) + "coquillage, à ×1500", fontsize=pt(15), color=ENCRE3, va="bottom", linespacing=1.35)
        ids = sorted([i for i in ids if i in net.index], key=lambda i: -net[i])
        for c, (jeu, i) in enumerate(ids):
            x = xg + c * (T + gap)
            f = EXPLO / "tuiles" / f"{jeu}_{i}_{g}.jpg"
            lot20 = i.startswith("20_")
            if f.exists():
                h = ax.imshow(np.asarray(Image.open(f).convert("RGB")), extent=(x, x + T, y + T, y), zorder=1, interpolation="lanczos")
                h.set_clip_path(boite(ax, x, y, T, T, fc="none", ec="none", r=10))
            if lot20:
                boite(ax, x - 3, y - 3, T + 6, T + 6, fc="none", ec=ENCRE, lw=3, r=12, zorder=3)
            nom = i.replace("_", "·") + (" · jury" if jeu == "jury" else "")
            ax.text(x, y + T + 22, nom, fontsize=pt(16.5), fontweight="bold" if lot20 else "normal", va="center", color=ENCRE)
            ax.text(x + T, y + T + 22, virgule(net[(jeu, i)]).replace("-", "−"), fontsize=pt(15), va="center", ha="right", color=ENCRE2)
            ax.plot([x, x + T], [y + T + 44, y + T + 44], color=PERLE, lw=6, solid_capstyle="round")
            ax.plot([x, x + T * (net[(jeu, i)] - lo) / (hi - lo)], [y + T + 44, y + T + 44], color=couleur(ordre), lw=6, solid_capstyle="round")
    ax.text(44, H - 40, "Encadrés : lot 20. Sous chaque tuile : netteté moyenne des images ×1500 du coquillage (logarithme de la variance du laplacien ; plus la barre est longue, plus c'est net).",
            fontsize=pt(14.5), color=ENCRE3, va="center")
    ax.text(44, H - 16, "20·3 : coquillage du jury dont l'ordre est connu par le tableau de réflectance ; il sert de témoin, jamais de réglage.",
            fontsize=pt(14.5), color=ENCRE3, va="center")
    return enregistrer(fig, "mise_au_point")


def fig_pistes_prise_de_vue():
    R = REF_F
    base = "logreg C=1 après retrait de ce que prédi"
    return foret("pistes_prise_de_vue", [
        ("On retire de la description ce que prédit…", "la netteté de l'image (un nombre)", R, base + "t : netteté", ""),
        ("On retire de la description ce que prédit…", "sa couleur (six nombres)", R, base + "t : couleur", ""),
        ("On retire de la description ce que prédit…", "sa luminosité et son contraste (quatre nombres)", R, base + "t : luminosité et contraste", ""),
        ("On retire de la description ce que prédit…", "les trois ensemble", R, base + "sent luminosité, contraste, couleur et netteté", ""),
        ("On retire de la description ce que prédit…", "les trois et leurs carrés", R, base + "sent luminosité, contraste, couleur et netteté et leurs carrés", ""),
        ("On ne garde que certaines tuiles de chaque image", "les 8 plus nettes sur 16", R + "-nettes8", "logreg C=1", ""),
        ("On ne garde que certaines tuiles de chaque image", "les 4 plus nettes", R + "-nettes4", "logreg C=1", ""),
        ("On ne garde que certaines tuiles de chaque image", "les 8 moins nettes (témoin)", R + "-floues8", "logreg C=1", ""),
    ], "La prise de vue dans la description")


def fig_pistes_description():
    c = "dinov2reg-b-couches tile224-r1-n16-"
    return foret("pistes_description", [
        ("Lecture des patchs", "écart-type des patchs (couche 6)", c + "mid-stdpatch xtous", "logreg C=1", ""),
        ("Lecture des patchs", "moyenne + écart-type réunis", "[dinov2reg-b tile224-r1-n16-mid-meanpatch + dinov2reg-b-couches tile224-r1-n16-mid-stdpatch] xtous", "logreg C=1", ""),
        ("Lecture des patchs", "écart-type entre les 16 tuiles d'une image", "dinov2reg-b tile224-r1-n16-mid-meanpatch xtous-ecart", "logreg C=1", ""),
        ("Lecture des patchs", "moyenne + écart-type entre tuiles", "dinov2reg-b tile224-r1-n16-mid-meanpatch xtous-moyenne+ecart", "logreg C=1", ""),
        ("Lecture des patchs", "moyenne sur les 8 symétries", "dinov2reg-b tile224-r1-n16-mid-meanpatch-d4 xtous", "logreg C=1", ""),
        ("Couches réunies", "couche 6 + couche 4", "[dinov2reg-b tile224-r1-n16-mid-meanpatch + dinov2reg-b-couches tile224-r1-n16-c04-meanpatch] xtous", "logreg C=1", ""),
        ("Couches réunies", "couche 6 + couche 8", "[dinov2reg-b tile224-r1-n16-mid-meanpatch + dinov2reg-b-couches tile224-r1-n16-c08-meanpatch] xtous", "logreg C=1", ""),
        ("Autre architecture", "ConvNeXt V2 (convolutif), avant-dernier étage", "convnextv2-b tile224-r1-n16-mid-meanpatch xtous", "logreg C=1", ""),
        ("Autre architecture", "ConvNeXt V2, sortie", "convnextv2-b tile224-r1-n16-meanpatch xtous", "logreg C=1", ""),
        ("Autre architecture", "DINOv2 + ConvNeXt V2 réunis", "[dinov2reg-b tile224-r1-n16-mid-meanpatch + convnextv2-b tile224-r1-n16-mid-meanpatch] xtous", "logreg C=1", ""),
    ], "Ce qu'on change dans la description des images")


def fig_pistes_microscope():
    t = "logreg C=1 appris sur les images d'origine, testé sur les images perturbées"
    f = lambda nom: f"dinov2reg-b-{nom} tile224-r1-n16-mid-meanpatch xtous"
    return foret("pistes_microscope", [
        ("Images de test modifiées, modèle inchangé", "plus sombres (luminosité × 0,7)", f("sombre"), t, ""),
        ("Images de test modifiées, modèle inchangé", "plus claires (luminosité × 1,3)", f("clair"), t, ""),
        ("Images de test modifiées, modèle inchangé", "teinte décalée (rouge × 1,1, bleu × 0,9)", f("teinte"), t, ""),
        ("Images de test modifiées, modèle inchangé", "floutées (1,5 px)", f("flou"), t, ""),
        ("Modèle appris aussi sur des copies modifiées", "copies sombres et floues", REF_F, "logreg C=1 appris sur les images d'origine et leurs copies assombries et floutées", ""),
        ("Modèle appris aussi sur des copies modifiées", "copies des quatre modifications", REF_F, "logreg C=1 appris sur les images d'origine et leurs copies assombries, éclaircies*", ""),
        ("Description insensible par construction", "tuiles en niveaux de gris", f("gris"), "logreg C=1", ""),
        ("Description insensible par construction", "gris, lumière et contraste égalisés", f("grisnorm"), "logreg C=1", ""),
        ("Description insensible par construction", "netteté égalisée (tout flouté)", f("flou"), "logreg C=1", ""),
    ], "Si le microscope était réglé autrement")


# ------------------------------------------------------------------ 4. stabilité des réponses du jury
def fig_stabilite():
    f = Path("reports") / "stabilite_jury.csv"
    if not f.exists():
        print("rien à tracer pour stabilite (", f, "absent )")
        return None
    d = pd.read_csv(f, dtype={"id_ind": str, "lot_retire": str})
    niveaux = [n for n in ("classe", "ordre", "famille", "genre") if n in set(d.niveau)]
    coquillages = list(dict.fromkeys(d.id_ind))
    lots = sorted((l for l in d.lot_retire.unique() if l != "aucun"), key=int)
    plein = d[d.lot_retire == "aucun"].set_index(["id_ind", "niveau"])
    L, H = 1664, 560
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, L), ax.set_ylim(H, 0), ax.set_axis_off()
    x0, larg, y0, pas_y, case = 150, 372, 118, 70, 24
    nom = {"classe": "Classe", "ordre": "Ordre", "famille": "Famille", "genre": "Genre"}
    n_ok = n_tot = 0
    for k, niveau in enumerate(niveaux):
        x = x0 + k * larg
        ax.text(x, 58, nom[niveau], fontsize=pt(20), fontweight="bold", va="center")
        for j, l in enumerate(lots):
            ax.text(x + j * case + case / 2 - 1, 92, l, fontsize=pt(11.5), ha="center", va="center", color=ENCRE3)
        for i, c in enumerate(coquillages):
            y = y0 + i * pas_y
            ref = plein.loc[(c, niveau)]
            g = d[(d.id_ind == c) & (d.niveau == niveau) & (d.lot_retire != "aucun")].set_index("lot_retire")
            for j, l in enumerate(lots):
                r = g.loc[l]
                meme = r.taxon == ref.taxon
                n_ok, n_tot = n_ok + int(meme), n_tot + 1
                part = float(np.clip(0.2 + 0.8 * (r.proba - 0.5) / 0.5, 0.2, 1.0))
                ax.add_patch(plt.Rectangle((x + j * case, y), case - 3, case - 3, color=teinte(SARCELLE, part) if meme else ROSE, lw=0, zorder=2))
                if not meme:
                    ax.plot([x + j * case + (case - 3) / 2], [y + (case - 3) / 2], "x", ms=6, color=FOND, mew=2, zorder=3)
                    ax.text(x + j * case + case / 2, y - 12, f"sans le lot {l} : {r.taxon} ({virgule(r.proba)})".replace("Gasteropode", "Gastéropode"),
                            fontsize=pt(13.5), ha="center", va="center", color=ROSE, fontweight="bold")
            ax.text(x, y + case + 15, f"{ref.taxon}".replace("Gasteropode", "Gastéropode"), fontsize=pt(16.5), va="center", color=ENCRE)
            ax.text(x + len(lots) * case - 3, y + case + 15, f"{virgule(ref.proba)}  (min. {virgule(g[g.taxon == ref.taxon].proba.min())})",
                    fontsize=pt(14.5), va="center", ha="right", color=ENCRE3)
    for i, c in enumerate(coquillages):
        y = y0 + i * pas_y
        ax.plot([44], [y + case / 2], "*", ms=19, color=FOND, mec=ENCRE, mew=1.8)
        ax.text(66, y + case / 2, c.replace("_", "·"), fontsize=pt(19), fontweight="bold", va="center")
    ax.text(x0 - 12, 92, "lot retiré", fontsize=pt(13), ha="right", va="center", color=ENCRE3)
    yb = H - 60
    ax.text(40, yb, f"{n_ok} réponses sur {n_tot} ne changent pas quand on réapprend le modèle sans un lot.", fontsize=pt(19), va="center", color=ENCRE)
    ax.text(40, yb + 24 + (case - 3) / 2, "probabilité de la réponse :", fontsize=pt(14.5), va="center", color=ENCRE2)
    xl = 228
    for q, t in ((0.55, "0,55"), (0.75, "0,75"), (1.0, "1")):
        ax.add_patch(plt.Rectangle((xl, yb + 24), case - 3, case - 3, color=teinte(SARCELLE, 0.2 + 0.8 * (q - 0.5) / 0.5), lw=0))
        ax.text(xl + case + 4, yb + 24 + (case - 3) / 2, t, fontsize=pt(14.5), va="center", color=ENCRE2)
        xl += 84
    ax.add_patch(plt.Rectangle((xl + 20, yb + 24), case - 3, case - 3, color=ROSE, lw=0))
    ax.plot([xl + 20 + (case - 3) / 2], [yb + 24 + (case - 3) / 2], "x", ms=6, color=FOND, mew=2)
    ax.text(xl + 20 + case + 4, yb + 24 + (case - 3) / 2, "la réponse change", fontsize=pt(14.5), va="center", color=ENCRE2)
    ax.text(L - 30, yb + 24 + (case - 3) / 2, "sous chaque bande : la réponse rendue, sa probabilité, et la plus basse des 13",
            fontsize=pt(14.5), va="center", ha="right", color=ENCRE3)
    return enregistrer(fig, "stabilite")


# ------------------------------------------------------------------ 5. le flou lu comme un ormeau ?
def fig_flou():
    """Hypothèse née de l'exploration : les ormeaux sont les images les moins nettes, le lot 20 aussi.
    À gauche l'indice (corrélation) ; puis deux tests : retirer la netteté de la description, flouter les images de test."""
    r = resultats()
    c = pd.read_csv(Path("reports") / "explo" / "coquillages.csv", dtype={"id_ind": str})
    ref = pd.read_csv(Path("reports") / "preds" / "R56.csv", dtype={"id_ind": str})
    ref = ref[ref.evalue & (ref.vrai != "Lepetellida")].merge(c[c.jeu == "etudiants"][["id_ind", "nettete"]], on="id_ind")
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    # 1. indice : netteté et probabilité « ormeau » des coquillages qui n'en sont pas
    ax = fig.add_axes([0.06, 0.17, 0.27, 0.66])
    for _, x in ref.iterrows():
        ax.plot([x.nettete], [x.p_Lepetellida], "o", ms=14, color=couleur(x.vrai), mec=FOND, mew=2, zorder=3)
    for i, dx, dy in (("20_4", 12, 0), ("19_1", 12, 0)):
        x = ref[ref.id_ind == i]
        if len(x):
            ax.annotate(i.replace("_", "·"), (x.nettete.iloc[0], x.p_Lepetellida.iloc[0]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=pt(15.5), fontweight="bold", va="center")
    f = Path("reports") / "predictions_jury_probas.csv"
    if f.exists():
        pj = pd.read_csv(f, dtype={"id_ind": str})
        pj = pj[(pj.niveau == "ordre") & (pj.taxon == "Lepetellida")].merge(c[(c.jeu == "jury") & (c.lot == 20)][["id_ind", "nettete"]], on="id_ind")
        for _, x in pj.iterrows():
            ax.plot([x.nettete], [x.proba], "*", ms=22, color=FOND, mec=ENCRE, mew=2, zorder=4)
            ax.annotate("jury " + x.id_ind.replace("_", "·"), (x.nettete, x.proba), xytext=(14, 0), textcoords="offset points", fontsize=pt(15), va="center")
    ax.set_xlim(-3.12, -1.98), ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([-3.0, -2.5, -2.0], ["flou", "", "net"])
    ax.set_yticks([0, 0.5, 1.0], ["0", "0,5", "1"])
    ax.tick_params(labelsize=pt(16))
    ax.set_xlabel("netteté moyenne des images du coquillage", fontsize=pt(17))
    ax.set_ylabel("probabilité « ormeau » (Lepetellida)", fontsize=pt(17))
    ax.set_title("L'indice", fontsize=pt(20), fontweight="bold", loc="left", pad=30, color=ENCRE)
    ax.text(0, 1.045, "coquillages qui ne sont pas des ormeaux, lot tenu à l'écart", transform=ax.transAxes, fontsize=pt(14.5), color=ENCRE3, va="bottom")
    # 2 et 3. deux tests de la même idée, même axe : chaque trait est un coquillage
    tous = pd.read_csv(Path("reports") / "preds" / "R56.csv", dtype={"id_ind": str})
    tous = tous[tous.evalue]
    etapes = [("On retire la netteté", "de la description, avant le classifieur", REF_F,
               "logreg C=1 après retrait de ce que prédit : netteté", "sans la netteté"),
              ("On floute les images", "de test seulement (1,5 px)", "dinov2reg-b-flou tile224-r1-n16-mid-meanpatch xtous",
               "logreg C=1 appris sur les images d'origine, testé sur les images perturbées", "floutées")]
    for k, (titre, sous, feat, clf, lib) in enumerate(etapes):
        ax = fig.add_axes([0.42 + k * 0.30, 0.17, 0.22, 0.66])
        ligne = une(r, "ordre", feat, clf)
        ax.set_title(titre, fontsize=pt(20), fontweight="bold", loc="left", pad=30, color=ENCRE)
        ax.text(0, 1.045, sous, transform=ax.transAxes, fontsize=pt(14.5), color=ENCRE3, va="bottom")
        ax.set_xlim(-0.35, 1.62), ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 1], ["référence", lib]), ax.set_yticks([0, 0.5, 1.0], ["0", "0,5", "1"])
        ax.tick_params(labelsize=pt(16))
        ax.grid(axis="x", visible=False)
        if ligne is None or not (Path("reports") / "preds" / f"{ligne.id}.csv").exists():
            ax.text(0.5, 0.5, "en attente", transform=ax.transAxes, ha="center", fontsize=pt(16), color=ENCRE3)
            continue
        q = pd.read_csv(Path("reports") / "preds" / f"{ligne.id}.csv", dtype={"id_ind": str})
        m = tous[["id_ind", "vrai", "p_Lepetellida"]].merge(q[["id_ind", "p_Lepetellida", "predit"]], on="id_ind", suffixes=("", "_2"))
        for _, x in m.iterrows():
            if k == 0:
                fort = abs(x.p_Lepetellida_2 - x.p_Lepetellida) >= 0.15
                alpha = 1 if fort else 0.45
            else:  # test du flou : presque tout monte, on ne nomme que 20·4
                fort, alpha = x.id_ind == "20_4", 0.8
            ax.plot([0, 1], [x.p_Lepetellida, x.p_Lepetellida_2], "-", color=couleur(x.vrai), lw=2.6 if fort else 1.6, alpha=1 if fort else alpha, zorder=3 if fort else 2)
            ax.plot([0, 1], [x.p_Lepetellida, x.p_Lepetellida_2], "o", ms=10 if fort else 7, color=couleur(x.vrai), mec=FOND, mew=1.5, alpha=1 if fort else min(1, alpha + 0.15), zorder=4 if fort else 2)
            if fort:
                ax.annotate(x.id_ind.replace("_", "·"), (1, x.p_Lepetellida_2), xytext=(11, 0), textcoords="offset points", fontsize=pt(14.5), fontweight="bold", va="center")
        f = Path("reports") / "stabilite_jury_nettete.csv"
        if k == 0 and f.exists():  # témoin : les deux coquillages du jury du lot 20, même modèle appris sur les 27 étiquetés
            sj = pd.read_csv(f, dtype={"id_ind": str})
            sj = sj[(sj.niveau == "ordre") & (sj.taxon == "Lepetellida") & sj.id_ind.isin(["20_3", "20_6"])]
            for i_, g in sj.groupby("id_ind"):
                a, b = g[g.modele == "référence"].proba, g[g.modele == "netteté neutralisée"].proba
                if len(a) and len(b):
                    ax.plot([0, 1], [a.iloc[0], b.iloc[0]], "--", color=ENCRE2, lw=1.6, zorder=3)
                    ax.plot([0, 1], [a.iloc[0], b.iloc[0]], "*", ms=17, color=FOND, mec=ENCRE, mew=1.8, zorder=5)
                    ax.annotate("jury " + i_.replace("_", "·"), (1, b.iloc[0]), xytext=(13, 0), textcoords="offset points", fontsize=pt(14), va="center")
        d = m.p_Lepetellida_2 - m.p_Lepetellida
        if k == 0:
            hors = d[~m.id_ind.str.startswith("20_")].abs().max()
            pied = f"hors lot 20 : au plus {virgule(hors)} d'écart  ·  ordre : {virgule(ligne.bal)} ({ligne.id})"
        else:
            non = m.vrai != "Lepetellida"
            pied = (f"non-ormeaux : {int((d[non] > 0.02).sum())} sur {int(non.sum())} montent, de {virgule(m.p_Lepetellida[non].mean())} à "
                    f"{virgule(m.p_Lepetellida_2[non].mean())} en moyenne  ·  ordre : {virgule(ligne.bal)} ({ligne.id})")
        ax.text(0.5, -0.19, pied, transform=ax.transAxes, ha="center", fontsize=pt(14.5), color=ENCRE2)
    leg = fig.add_axes([0, 0, 1, 1])
    leg.set_xlim(0, L), leg.set_ylim(H, 0), leg.set_axis_off()
    x = 100
    for nom, lib in (("Trochida", "Trochida"), ("Pteriida", "Pteriida"), ("Lepetellida", "ormeaux")):
        leg.plot([x], [H - 30], "o", ms=10, color=couleur(nom), mec=FOND, mew=1.5)
        leg.text(x + 14, H - 30, lib, fontsize=pt(14.5), va="center", color=ENCRE2)
        x += 40 + 9.5 * len(lib)
    leg.plot([x + 6], [H - 30], "*", ms=15, color=FOND, mec=ENCRE, mew=1.6)
    leg.text(x + 22, H - 30, "jury, lot 20", fontsize=pt(14.5), va="center", color=ENCRE2)
    return enregistrer(fig, "flou")


# ------------------------------------------------------------------ 6. pourquoi la surexposition casse le modèle
def fig_exposition():
    """La luminosité moyenne des 981 images étiquetées, et où tombent leurs copies assombries (× 0,7) et éclaircies (× 1,3).
    Lecture : assombrir reste dans ce que le jeu contient déjà, éclaircir en sort. Scores : lignes de RESULTS (ordre, par lot)."""
    from .figures_explo import EXPLO, cmap_iris

    r = resultats()
    im = pd.read_csv(EXPLO / "images.csv", dtype={"id_ind": str})
    e, j = im[im.jeu == "etudiants"].luminosite.to_numpy(), im[im.jeu == "jury"].luminosite.to_numpy()
    M = "tile224-r1-n16-mid-meanpatch xtous"
    c_orig = "logreg C=1 appris sur les images d'origine, testé sur les images perturbées"
    c_tout = "logreg C=1 appris sur les images d'origine et leurs copies assombries, éclaircies, teintées et floutées"
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0.045, 0.2, 0.91, 0.5])
    bords = np.linspace(0.15, 1.0, 120)
    centres, pas = (bords[:-1] + bords[1:]) / 2, bords[1] - bords[0]
    haut = 0
    series = [("sombre", np.clip(e * 0.7, 0, 1), "assombries (× 0,7)", ENCRE2), (None, e, "telles qu'elles sont", ENCRE),
              ("clair", np.clip(e * 1.3, 0, 1), "éclaircies (× 1,3)", ROSE)]
    for pert, v, lib, coul in series:
        h = np.histogram(v, bords)[0] / len(v) / pas
        haut = max(haut, h.max())
        xs, ys = np.repeat(bords, 2)[1:-1], np.repeat(h, 2)
        if pert is None:  # le jeu lui-même : nappe irisée
            nappe = ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(0.3, 0.88, 0, h.max() * 1.02), aspect="auto", cmap=cmap_iris(), alpha=0.95, zorder=2)
            from matplotlib.patches import Polygon

            poly = Polygon(np.column_stack([np.r_[xs[0], xs, xs[-1]], np.r_[0, ys, 0]]), transform=ax.transData, fc="none", ec="none")
            ax.add_patch(poly)
            nappe.set_clip_path(poly)
            ax.plot(xs, ys, color=ENCRE, lw=1.6, zorder=3)
        else:
            ax.fill_between(xs, 0, ys, color=teinte(coul, 0.16), lw=0, zorder=1)
            ax.plot(xs, ys, color=coul, lw=1.8, zorder=2, ls=(0, (4, 2)))
    ax.set_xlim(0.15, 1.0), ax.set_ylim(-haut * 0.11, haut * 1.1)
    ax.set_yticks([]), ax.grid(False)
    ax.plot([0.15, 1.0], [0, 0], color=BORD, lw=1.5, zorder=4)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0.2, 1.01, 0.1), [f"{int(round(t * 100))} %" for t in np.arange(0.2, 1.01, 0.1)])
    ax.tick_params(labelsize=pt(15.5))
    ax.set_xlabel("luminosité moyenne de l'image", fontsize=pt(16.5), labelpad=8)
    # la plage que le jeu contient, et les images du jury
    lo, hi = e.min(), e.max()
    ax.axvspan(lo, hi, ymin=0.09, ymax=1, color=PERLE, alpha=0.75, zorder=0, lw=0)
    for x in (lo, hi):
        ax.plot([x, x], [0, haut * 1.1], color=BORD, lw=1.5, zorder=0.5)
    ax.spines["bottom"].set_visible(False)
    ax.plot(j, np.full(len(j), -haut * 0.055), "|", ms=11, mew=1.2, color=NEUTRE, alpha=0.7, zorder=5)
    ax.text(0.158, -haut * 0.055, "images du jury", fontsize=pt(13.5), color=ENCRE3, va="center")
    fond = fig.add_axes([0, 0, 1, 1])
    fond.set_xlim(0, L), fond.set_ylim(H, 0), fond.set_axis_off()
    X = lambda v: (0.045 + 0.91 * (v - 0.15) / 0.85) * L
    fond.text(X((lo + hi) / 2), 152, "ce que le jeu étiqueté contient", fontsize=pt(15), ha="center", va="center", color=ENCRE3)
    fond.annotate("", (X(lo) + 4, 168), (X(hi) - 4, 168), arrowprops=dict(arrowstyle="<->", color=BORD, lw=1.8))
    # au-dessus de chaque nappe : le réglage et ce que fait le modèle
    for pert, v, lib, coul in series:
        x = X(np.median(v))
        if pert is None:
            a, b = une(r, "ordre", REF_F), une(r, "ordre", REF_F, c_tout)
        else:
            f = f"dinov2reg-b-{pert} {M}"
            a, b = une(r, "ordre", f, c_orig), une(r, "ordre", f, c_tout + ", testé sur les images perturbées")
        fond.text(x, 52, lib, fontsize=pt(18), fontweight="bold", ha="center", va="center", color=coul)
        if a is not None and b is not None:
            fond.text(x, 84, f"ordre : {virgule(a.bal)}", fontsize=pt(21), fontweight="bold", ha="center", va="center", color=ROSE if a.bal < 0.6 else ENCRE)
            fond.text(x, 114, f"modèle durci : {virgule(b.bal)}   ({a.id}, {b.id})", fontsize=pt(14.5), ha="center", va="center", color=SARCELLE)
    n_clair, n_sombre = float((e * 1.3 > hi).mean()), float((e * 0.7 < lo).mean())
    fond.text(40, H - 54, f"Éclaircies, {int(round(n_clair * 10))} images sur 10 deviennent plus claires que la plus claire du jeu : le modèle n'a jamais rien vu de tel. "
              f"Assombries, {'une image sur ' + str(int(round(1 / n_sombre))) if n_sombre >= 0.01 else 'moins d' + chr(39) + 'une image sur 100'} sort de la plage : le lot 20 et quelques zones sont déjà sombres.",
              fontsize=pt(15.5), va="center", color=ENCRE)
    fond.text(40, H - 24, "981 images micro étiquetées. Position des copies : luminosité multipliée, saturation non comptée. Traits gris : les 258 images du jury, telles qu'elles sont. "
              "Ordre : exactitude équilibrée, un lot entier tenu à l'écart.", fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "exposition")


# ------------------------------------------------------------------ 7. le seuil d'hésitation tient à un coquillage
def fig_seuil():
    """Niveau « ordre », garantie 90 % : le seuil conforme est la probabilité que le deuxième coquillage le plus mal lu donne à son
    vrai ordre (19 coquillages de calibrage, lot tenu à l'écart). Deux pipelines, deux seuils, et la réponse de 16·1 change de profondeur.
    Rien n'est calculé ici : prédictions du juge (R56, R841), seuils lus dans les fiches des modèles, probabilités du jury déjà écrites."""
    import json

    cas = [("Pipeline rendu", "R56", Path("modeles") / "nacre_micro.json", Path("reports") / "predictions_jury_probas.csv",
            "Pteriida ou Veneroida : la réponse s'arrête à « Bivalve »"),
           ("Pipeline durci (essai)", "R841", Path("modeles") / "nacre_micro_durci.json", Path("reports") / "predictions_jury_durci_probas.csv",
            "Pteriida seul : la réponse descend jusqu'à Pinctada")]
    if not all(f.exists() and g.exists() for _, _, f, g, _ in cas):
        print("rien à tracer pour seuil (fiches de modèle ou probabilités du jury absentes)")
        return None
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    fond = fig.add_axes([0, 0, 1, 1])
    fond.set_xlim(0, L), fond.set_ylim(H, 0), fond.set_axis_off()
    for k, (titre, rid, fiche, fj, verdict) in enumerate(cas):
        x0 = 0.05 + k * 0.49
        ax = fig.add_axes([x0, 0.215, 0.43, 0.595])
        ax.set_xlim(-0.03, 1.03), ax.set_ylim(0, 1)
        ax.set_yticks([]), ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0,25", "0,5", "0,75", "1"])
        ax.tick_params(labelsize=pt(15))
        ax.set_xlabel("probabilité", fontsize=pt(15.5), labelpad=4)
        seuil = json.loads(fiche.read_text(encoding="utf-8"))["niveaux"]["ordre"]["seuils_proba"]["90%"]
        d = pd.read_csv(Path("reports") / "preds" / f"{rid}.csv", dtype={"id_ind": str})
        d = d[d.evalue].copy()
        d["p"] = [x[f"p_{x.vrai}"] for _, x in d.iterrows()]
        d = d.sort_values("p").reset_index(drop=True)
        ax.axvspan(-0.03, seuil, color=teinte(ROSE, 0.10), lw=0, zorder=0)
        ax.plot([seuil, seuil], [0.02, 0.9], color=ROSE, lw=2.5, zorder=1)
        ax.text(seuil + 0.012, 0.93, f"seuil {virgule(seuil)}", fontsize=pt(17), fontweight="bold", color=ROSE, va="center")
        # rangée du haut : les 19 coquillages de calibrage, empilés quand ils se touchent
        y_cal, piles = 0.56, {}
        for n, x in d.iterrows():
            b = int(round(x.p / 0.03))
            piles[b] = piles.get(b, 0) + 1
            y = y_cal + (piles[b] - 1) * 0.055
            ax.plot([x.p], [y], "o", ms=13, color=couleur(x.vrai), mec=ENCRE if n == 1 else FOND, mew=2.4 if n == 1 else 1.8, zorder=3)
            if n < 3:
                ax.annotate(x.id_ind.replace("_", "·"), (x.p, y), xytext=(-13 if n < 2 else 13, 0), textcoords="offset points", ha="right" if n < 2 else "left",
                            va="center", fontsize=pt(14.5), fontweight="bold" if n == 1 else "normal", color=ENCRE if n == 1 else ENCRE2)
        ax.text(1.03, y_cal - 0.085, "19 coquillages étiquetés, lot tenu à l'écart :" + chr(10) + "probabilité donnée à leur vrai ordre", fontsize=pt(14.5),
                color=ENCRE3, ha="right", va="top", linespacing=1.35)
        # rangée du bas : les candidats de 16·1
        pj = pd.read_csv(fj, dtype={"id_ind": str})
        pj = pj[(pj.id_ind == "16_1") & (pj.niveau == "ordre")].sort_values("proba")
        y_j = 0.2
        ax.plot([-0.03, 1.03], [0.4, 0.4], color=GRILLE, lw=1.5, zorder=0.5)
        for _, x in pj.iterrows():
            garde = x.proba >= seuil
            ax.plot([x.proba], [y_j], "o", ms=15, color=couleur(x.taxon) if garde else FOND, mec=couleur(x.taxon), mew=2.4, zorder=3)
            if x.proba > 0.1:
                pres = abs(x.proba - seuil) < 0.15
                ax.annotate(f"{x.taxon} {virgule(x.proba)}", (x.proba, y_j), xytext=((-8 if garde else 8) if pres else 0, 21), textcoords="offset points",
                            ha=("left" if garde else "right") if pres else "center", va="center",
                            fontsize=pt(15), fontweight="bold" if garde else "normal", color=ENCRE if garde else ENCRE3)
        ax.text(1.03, y_j - 0.09, "jury 16·1 : ses ordres candidats", fontsize=pt(14.5), color=ENCRE3, ha="right", va="top")
        fond.text(x0 * L, 50, titre, fontsize=pt(21), fontweight="bold", va="center", color=ENCRE)
        fond.text(x0 * L, 84, verdict, fontsize=pt(16.5), va="center", color=ENCRE2)
    fs = Path("reports") / "stabilite_seuils.csv"
    if fs.exists():  # la règle d'arrêt rejouée avec d'autres coquillages de calibrage tirés au sort (nacre.taxo.seuils)
        ss = pd.read_csv(fs, dtype={"id_ind": str})
        r16 = ss[(ss.id_ind == "16_1") & ss.rendue].part.iloc[0]
        autres = ss[(ss.id_ind != "16_1") & ss.rendue].part.min()
        fond.text(40, H - 70, f"Règle d'arrêt rejouée {int(ss.n_tirages.iloc[0]):,} fois avec d'autres coquillages de calibrage tirés au sort : 16·1 s'arrête à « Bivalve » ".replace(",", " ")
                  + f"{int(round(r16 * 10))} fois sur 10 et descend plus bas les autres fois ; les quatre autres réponses rendues tiennent dans {int(np.floor(autres * 100))} % des tirages ou plus.",
                  fontsize=pt(15.5), va="center", color=ENCRE)
    fond.text(40, H - 40, "Garantie 90 % : un ordre candidat est gardé si sa probabilité atteint le seuil (rond plein), écarté sinon (rond vide). "
              "Le seuil est la probabilité du deuxième coquillage le plus mal lu (cerclé de noir).", fontsize=pt(14), va="center", color=ENCRE3)
    fond.text(40, H - 16, "Du pipeline rendu au pipeline durci, 20·4 passe de 0,14 à 0,27 : le deuxième n'est plus le même coquillage et le seuil saute, "
              "alors que les probabilités de 16·1 bougent à peine.", fontsize=pt(14), va="center", color=ENCRE3)
    return enregistrer(fig, "seuil")


# ------------------------------------------------------------------ 8. la courbe d'exposition
VIOLET = "#6B4FD8"


def fig_dose():
    """Exactitude par lot quand la luminosité des images de test est multipliée (× 0,5 à × 1,5), pour trois modèles :
    appris sur les images d'origine, durci (copies × 0,7 et × 1,3 entre autres), et gris normalisé par tuile (aucune copie).
    Tout vient de RESULTS (expériences robustesse, durci, dose, norme)."""
    r = resultats()
    M = "tile224-r1-n16-mid-meanpatch xtous"
    c_orig = "logreg C=1 appris sur les images d'origine, testé sur les images perturbées"
    c_tout = "logreg C=1 appris sur les images d'origine et leurs copies assombries, éclaircies, teintées et floutées"
    c_norm = "logreg C=1 appris sur les images d'origine en gris normalisé, testé sur les images perturbées puis normalisées"
    gains = [(0.5, "gain050"), (0.7, "sombre"), (1.0, None), (1.15, "gain115"), (1.3, "clair"), (1.5, "gain150")]
    norme = {1.0: ("dinov2reg-b-grisnorm " + M, "logreg C=1"), 1.3: ("dinov2reg-b-clairnorm " + M, c_norm), 1.5: ("dinov2reg-b-gain150norm " + M, c_norm)}

    def ligne(niveau, modele, g, nom):
        if modele == "norme":
            return une(r, niveau, *norme[g]) if g in norme else None
        if nom is None:
            return une(r, niveau, REF_F) if modele == "origine" else une(r, niveau, REF_F, c_tout)
        f = f"dinov2reg-b-{nom} {M}"
        return une(r, niveau, f, c_orig) if modele == "origine" else une(r, niveau, f, c_tout + ", testé sur les images perturbées")

    modeles = [("origine", "appris sur les images d'origine", ENCRE), ("durci", "durci : appris aussi sur des copies modifiées", SARCELLE),
               ("norme", "tuiles en gris, lumière et contraste fixés (aucune copie)", VIOLET)]
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    manque = False
    for k, niveau in enumerate(("classe", "ordre")):
        ax = fig.add_axes([0.07 + k * 0.48, 0.25, 0.4, 0.57])
        ref = une(r, niveau, REF_F)
        ax.axhspan(ref.bas, ref.haut, color=PERLE, lw=0, zorder=0)
        ax.axvspan(0.7, 1.3, ymin=0, ymax=0.035, color=teinte(SARCELLE, 0.45), lw=0, zorder=1)
        for m, lib, coul in modeles:
            pts = [(g, ligne(niveau, m, g, nom)) for g, nom in gains]
            pts = [(g, x) for g, x in pts if x is not None]
            manque |= len(pts) < (3 if m == "norme" else len(gains))
            if not pts:
                continue
            xs, ys = [g for g, _ in pts], [x.bal for _, x in pts]
            dec = {"origine": 0.982, "durci": 1.0, "norme": 1.018}[m]  # barres d'intervalle décalées pour ne pas se recouvrir
            for g, x in pts:
                ax.plot([g * dec, g * dec], [x.bas, x.haut], "-", color=teinte(coul, 0.38), lw=2.2, zorder=2, solid_capstyle="round")
            ax.plot(xs, ys, "-", color=coul, lw=2.6, zorder=3, solid_capstyle="round")
            ax.plot(xs, ys, "o", ms=10, color=coul, mec=FOND, mew=2, zorder=4)
            for g, x in pts:
                if niveau == "classe" and g == 1.5 and m != "norme":
                    ax.annotate(virgule(x.bal), (g, x.bal), xytext=(24, 0), textcoords="offset points", ha="center", va="center",
                                fontsize=pt(13.5), color=coul, fontweight="bold")
            if niveau == "ordre":
                for g, x in pts:
                    if g != 1.0 and m != "norme" and (m != "origine" or x.bal < 0.75 or g in (0.5,)):
                        ax.annotate(virgule(x.bal), (g, x.bal), xytext=(0, 13 if m != "origine" else -15), textcoords="offset points", ha="center", va="center",
                                    fontsize=pt(13.5), color=coul, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(0.45, 1.62), ax.set_ylim(0.25, 1.03)
        ax.set_xticks([g for g, _ in gains], ["× 0,5", "× 0,7", "telles\nquelles", "× 1,15", "× 1,3", "× 1,5"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_yticks([0.4, 0.6, 0.8, 1.0], ["0,4", "0,6", "0,8", "1"])
        ax.tick_params(labelsize=pt(15))
        ax.grid(axis="x", visible=False)
        ax.set_title({"classe": "Classe", "ordre": "Ordre"}[niveau], fontsize=pt(21), fontweight="bold", loc="left", pad=16, color=ENCRE)
        ax.set_xlabel("luminosité des images de test", fontsize=pt(15.5), labelpad=6)
        if k == 0:
            ax.set_ylabel("exactitude équilibrée, par lot", fontsize=pt(15.5))
    fond = fig.add_axes([0, 0, 1, 1])
    fond.set_xlim(0, L), fond.set_ylim(H, 0), fond.set_axis_off()
    x = 60
    for m, lib, coul in modeles:
        fond.plot([x, x + 34], [H - 52, H - 52], "-", color=coul, lw=2.6, solid_capstyle="round")
        fond.plot([x + 17], [H - 52], "o", ms=9, color=coul, mec=FOND, mew=1.8)
        fond.text(x + 46, H - 52, lib, fontsize=pt(15), va="center", color=ENCRE2)
        x += 46 + 8.6 * len(lib) + 40
    fond.text(60, H - 22, "Bande perle : intervalle de la référence. Barre verticale : intervalle à 95 % de chaque point. Trait vert d'eau sous l'axe : gains vus par le modèle durci à l'entraînement (× 0,7 et × 1,3)."
              + ("  Points manquants : calcul en cours." if manque else ""), fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "dose")


# ------------------------------------------------------------------ 10. le mur des essais
def mur(niveau: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Juste (True) ou faux (False) : un coquillage par ligne, un essai par colonne. Essais du niveau donné, un lot tenu à l'écart,
    sur les images d'origine (les tests sur images modifiées mesurent autre chose). Colonnes rangées du meilleur score au plus faible."""
    r = resultats()
    r = r[(r.niveau == niveau) & (r.split == "lot") & ~r.classifieur.str.contains("perturb")].sort_values(["bal", "id"], ascending=[False, True])
    cols = {}
    for rid in r.id:
        f = Path("reports") / "preds" / f"{rid}.csv"
        if f.exists():
            d = pd.read_csv(f, dtype={"id_ind": str})
            d = d[d.evalue].set_index("id_ind")
            cols[rid] = d.predit == d.vrai
    m = pd.DataFrame(cols)
    m = m.loc[(1 - m.mean(axis=1)).sort_values(ascending=False, kind="stable").index]
    return m, r.set_index("id")


def fig_mur():
    """Tous les essais de la nuit et du vendredi, relus coquillage par coquillage : qui est lu faux, et par combien d'essais.
    Lecture : les erreurs ne se déplacent pas d'un modèle à l'autre, elles tiennent à quelques coquillages. Rien n'est recalculé :
    prédictions enregistrées par le juge (reports/preds), scores de RESULTS."""
    from matplotlib.colors import ListedColormap, to_rgb

    c = pd.read_csv(Path("reports") / "explo" / "coquillages.csv", dtype={"id_ind": str})
    ordre_de = c[c.jeu == "etudiants"].set_index("id_ind").ordre
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, L), ax.set_ylim(H, 0), ax.set_axis_off()
    juste, faux = "#E7E2D7", ROSE
    cm = ListedColormap([to_rgb(faux), to_rgb(juste)])
    y0, pas = 112, 16.4
    for k, (niveau, nom) in enumerate([("classe", "Classe"), ("ordre", "Ordre")]):
        m, r = mur(niveau)
        xg = 118 + k * 812
        larg = 560
        n_e, n_c = m.shape[1], m.shape[0]
        ax.text(xg - 78, 50, nom, fontsize=pt(22), fontweight="bold", va="center", color=ENCRE)
        ax.text(xg - 78, 82, f"{n_c} coquillages évalués, {n_e} essais", fontsize=pt(15.5), va="center", color=ENCRE2)
        part = 1 - m.mean(axis=1)
        for i, ident in enumerate(m.index):
            y = y0 + i * pas
            ax.imshow(m.loc[[ident]].to_numpy(dtype=float), extent=(xg, xg + larg, y + pas - 2.4, y), aspect="auto", cmap=cm, vmin=0, vmax=1,
                      interpolation="nearest", zorder=2)
            fort = part[ident] >= 0.5
            ax.plot([xg - 64], [y + pas / 2 - 1.2], "o", ms=7.5, color=couleur(ordre_de.get(ident)), mec=FOND, mew=0.8, zorder=3)
            ax.text(xg - 52, y + pas / 2 - 1.2, ident.replace("_", "·"), fontsize=pt(13.2), va="center", fontweight="bold" if fort else "normal",
                    color=ENCRE if fort else ENCRE2)
            if part[ident] >= 0.095:
                ax.text(xg + larg + 10, y + pas / 2 - 1.2, f"{int(round(part[ident] * 100))} %", fontsize=pt(13.2), va="center",
                        fontweight="bold" if fort else "normal", color=ROSE if fort else ENCRE3)
        yb = y0 + n_c * pas
        ref = list(m.columns).index(ID_REF[niveau])
        xr = xg + (ref + 0.5) * larg / n_e
        ax.plot([xr], [y0 - 9], marker="v", ms=8, color=ENCRE, zorder=4)
        ax.text(xr + 9, y0 - 10, "référence", fontsize=pt(13), va="center", color=ENCRE)
        ax.text(xg, yb + 13, "← meilleurs scores", fontsize=pt(13), va="center", color=ENCRE3)
        ax.text(xg + larg, yb + 13, "scores les plus faibles →", fontsize=pt(13), va="center", ha="right", color=ENCRE3)
        ax.text(xg + larg + 10, y0 - 10, "faux dans", fontsize=pt(13), va="center", color=ENCRE3)
        if niveau == "ordre":
            durs = [i for i in m.index if part[i] >= 0.85]
            reste = part.drop(durs)
            ya = yb + 46
            ax.text(xg - 78, ya, ", ".join(d.replace("_", "·") for d in durs) + f" : faux dans {int(round(part[durs].min() * 100))} % des essais ou plus.",
                    fontsize=pt(16.5), fontweight="bold", va="center", color=ENCRE)
            ax.text(xg - 78, ya + 27, f"Les {len(reste)} autres : {int(round(reste.median() * 100))} % en médiane, {int(round(reste.max() * 100))} % au plus"
                    f" ({reste.idxmax().replace('_', '·')}).", fontsize=pt(15.5), va="center", color=ENCRE2)
            lot4 = [i for i in m.index[:5] if i.startswith("4_")]
            ax.text(xg - 78, ya + 60, f"{len(lot4)} des 5 premiers viennent du lot 4 : un seul autre lot porte leur ordre, et c'est une autre espèce.",
                    fontsize=pt(14.5), va="center", color=ENCRE2)
            ax.text(xg - 78, ya + 84, "Changer de réseau, de couche, de classifieur ou de prétraitement ne déplace pas les erreurs.",
                    fontsize=pt(14.5), va="center", color=ENCRE3)
    ax.text(40, H - 16, "Essais sur les images d'origine, un lot entier tenu à l'écart. Les essais ne sont pas indépendants : beaucoup partagent la même "
            "description des images. Trait rose : cet essai lit ce coquillage faux. Pastille : ordre du coquillage.", fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "mur")


# ------------------------------------------------------------------ 11. lot ou taxon ?
def fig_lot_taxon():
    """Le modèle lit-il le lot ou le taxon ? Deux mesures, toutes deux déjà dans RESULTS et dans les prédictions du juge.
    À gauche : chaque lot recentré sur sa moyenne (R889, R891), le score retombe au hasard. À droite : le lot 20, seul lot qui mêle
    les deux classes, tenu entièrement à l'écart : la référence (R54) range ses quatre coquillages du bon côté."""
    r = resultats()
    rec = "logreg C=1 après recentrage*"
    if une(r, "classe", REF_F, rec) is None:
        print("rien à tracer pour lot_taxon (recentrage absent de RESULTS)")
        return None
    c = pd.read_csv(Path("reports") / "explo" / "coquillages.csv", dtype={"id_ind": str})
    ordre_de = c[c.jeu == "etudiants"].set_index("id_ind").ordre
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    fond = fig.add_axes([0, 0, 1, 1])
    fond.set_xlim(0, L), fond.set_ylim(H, 0), fond.set_axis_off()
    # --- mesure 1 : recentrage
    fond.text(60, 52, "Mesure 1 · on retire à chaque lot sa moyenne", fontsize=pt(21), fontweight="bold", va="center", color=ENCRE)
    fond.text(60, 86, "12 lots sur 13 ne contiennent qu'un ordre : il ne reste rien", fontsize=pt(16.5), va="center", color=ENCRE2)
    ax = fig.add_axes([0.105, 0.33, 0.33, 0.42])
    ax.set_xlim(0.12, 1.1), ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0], ["Classe", "Ordre"])
    ax.tick_params(axis="y", labelsize=pt(17), length=0, pad=10)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0], ["0,2", "0,4", "0,6", "0,8", "1"])
    ax.tick_params(axis="x", labelsize=pt(15))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("exactitude équilibrée, un lot tenu à l'écart", fontsize=pt(15), labelpad=6)
    for y, niveau, hasard in [(1, "classe", 0.5), (0, "ordre", 1 / 3)]:
        a, b = une(r, niveau, REF_F), une(r, niveau, REF_F, rec)
        ax.plot([hasard, hasard], [y - 0.34, y - 0.08], color=ENCRE3, lw=1.6, ls=(0, (2, 2)), zorder=1)
        ax.text(hasard, y - 0.46, f"hasard {virgule(hasard)}", fontsize=pt(13), ha="center", va="center", color=ENCRE3)
        ax.annotate("", xy=(b.bal + 0.035, y), xytext=(a.bal - 0.035, y), arrowprops=dict(arrowstyle="-|>", color=teinte(ROSE, 0.55), lw=2.2, shrinkA=0, shrinkB=0), zorder=2)
        for x, coul in [(a, ENCRE), (b, ROSE)]:
            ax.plot([x.bas, x.haut], [y + 0.2, y + 0.2], "-", color=teinte(coul, 0.4), lw=3, solid_capstyle="round", zorder=2)
        ax.plot([a.bal], [y], "o", ms=15, color=ENCRE, mec=FOND, mew=2.2, zorder=4)
        ax.plot([b.bal], [y], "o", ms=15, color=ROSE, mec=FOND, mew=2.2, zorder=4)
        ax.text(a.bal, y + 0.4, virgule(a.bal), fontsize=pt(16), fontweight="bold", ha="center", va="center", color=ENCRE)
        ax.text(b.bal, y + 0.4, virgule(b.bal), fontsize=pt(16), fontweight="bold", ha="center", va="center", color=ROSE)
    fond.plot([70], [H - 118], "o", ms=11, color=ENCRE, mec=FOND, mew=1.8)
    fond.text(86, H - 118, "référence", fontsize=pt(14.5), va="center", color=ENCRE2)
    fond.plot([200], [H - 118], "o", ms=11, color=ROSE, mec=FOND, mew=1.8)
    fond.text(216, H - 118, "lots recentrés (R889, R891)", fontsize=pt(14.5), va="center", color=ENCRE2)
    fond.text(60, H - 78, "Le signal est entre les lots : à l'intérieur d'un lot,", fontsize=pt(15), va="center", color=ENCRE2)
    fond.text(60, H - 54, "rien ne sépare le taxon de la séance de prise de vue.", fontsize=pt(15), va="center", color=ENCRE2)
    # --- mesure 2 : le lot 20
    x0 = 900
    fond.text(x0, 52, "Mesure 2 · le seul lot qui mêle les deux classes", fontsize=pt(21), fontweight="bold", va="center", color=ENCRE)
    fond.text(x0, 86, "Lot 20 tenu à l'écart : même séance, deux bivalves, deux gastéropodes", fontsize=pt(16.5), va="center", color=ENCRE2)
    bx = fig.add_axes([0.61, 0.33, 0.35, 0.42])
    bx.set_xlim(-0.03, 1.03), bx.set_ylim(-0.7, 3.7)
    bx.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0,25", "0,5", "0,75", "1"])
    bx.tick_params(axis="x", labelsize=pt(15))
    bx.set_yticks([])
    bx.grid(False)
    bx.spines["left"].set_visible(False)
    bx.set_xlabel("probabilité « gastéropode » donnée par le modèle", fontsize=pt(15), labelpad=6)
    bx.axvspan(-0.03, 0.5, color=teinte(SARCELLE, 0.07), lw=0, zorder=0)
    bx.axvspan(0.5, 1.03, color=teinte(VIOLET, 0.06), lw=0, zorder=0)
    bx.plot([0.5, 0.5], [-0.7, 3.7], color=ENCRE3, lw=1.4, zorder=1)
    bx.text(0.25, 3.95, "← lu bivalve", fontsize=pt(14), va="center", ha="center", color=SARCELLE, clip_on=False)
    bx.text(0.75, 3.95, "lu gastéropode →", fontsize=pt(14), va="center", ha="center", color=VIOLET, clip_on=False)
    m, _ = mur("classe")
    essais = {rid: pd.read_csv(Path("reports") / "preds" / f"{rid}.csv", dtype={"id_ind": str}).set_index("id_ind") for rid in m.columns}
    ref = essais[ID_REF["classe"]]
    lot20 = [i for i in ref.index if i.startswith("20_")]
    for k, ident in enumerate(lot20):
        y = len(lot20) - 1 - k
        ps = [e.loc[ident, "p_Gasteropode"] for e in essais.values() if "p_Gasteropode" in e.columns and ident in e.index]
        bx.plot(ps, [y - 0.24] * len(ps), "|", ms=9, color=teinte(couleur(ordre_de[ident]), 0.5), mew=1.1, zorder=2)
        pr = ref.loc[ident, "p_Gasteropode"]
        bx.plot([pr], [y + 0.08], "o", ms=15, color=couleur(ordre_de[ident]), mec=FOND, mew=2.2, zorder=4)
        bx.text(pr, y + 0.44, virgule(pr), fontsize=pt(15), fontweight="bold", ha="center", va="center", color=ENCRE)
        vrai = ref.loc[ident, "vrai"].replace("Gasteropode", "gastéropode").replace("Bivalve", "bivalve")
        fond.text(x0, (1 - 0.33 - 0.42) * H + (3.7 - y - 0.08) / 4.4 * 0.42 * H - 9, ident.replace("_", "·"), fontsize=pt(16.5), fontweight="bold", va="center", color=ENCRE)
        fond.text(x0, (1 - 0.33 - 0.42) * H + (3.7 - y - 0.08) / 4.4 * 0.42 * H + 13, vrai, fontsize=pt(13.5), va="center", color=ENCRE3)
    justes = int(m.loc[lot20].all(axis=0).sum())
    fond.text(x0, H - 118, "Rond : la référence (R54). Petits traits : les " + str(m.shape[1]) + " essais de classe par lot.", fontsize=pt(14.5), va="center", color=ENCRE2)
    fond.text(x0, H - 78, "Un modèle qui lirait le lot rangerait les quatre du même côté : deux justes au plus.", fontsize=pt(15), va="center", color=ENCRE2)
    fond.text(x0, H - 54, f"La référence a les quatre justes, comme {justes} essais sur {m.shape[1]}.", fontsize=pt(15), fontweight="bold", va="center", color=ENCRE)
    fond.text(60, H - 16, "À l'ordre, le même contrôle ne passe pas : les deux gastéropodes du lot 20 (un Trochida, un ormeau) sont lus ormeau tous les deux. Deux coquillages : il faudrait d'autres lots mêlés pour trancher.",
              fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "lot_taxon")


# ------------------------------------------------------------------ 12. qui est confondu avec qui
def fig_confusions():
    """Question 4 du sujet, vue sur tous les essais à la fois : pour chaque ordre évaluable par lot, où vont les lectures.
    Un ruban = une part des lectures (coquillage × essai) ; pâle quand la lecture est juste, plein quand elle est fausse.
    Rien n'est recalculé : prédictions du juge pour les essais par lot sur les images d'origine (les mêmes que le mur)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Chemin

    m, _ = mur("ordre")
    lignes = []
    for rid in m.columns:
        d = pd.read_csv(Path("reports") / "preds" / f"{rid}.csv", dtype={"id_ind": str})
        lignes.append(d[d.evalue][["id_ind", "vrai", "predit"]])
    d = pd.concat(lignes)
    t = pd.crosstab(d.vrai, d.predit)
    gauche = [o for o in ("Lepetellida", "Trochida", "Pteriida") if o in t.index]
    droite = [o for o in ("Lepetellida", "Trochida", "Pteriida", "Veneroida") if o in t.columns] + [o for o in t.columns if o not in ("Lepetellida", "Trochida", "Pteriida", "Veneroida")]
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, L), ax.set_ylim(H, 0), ax.set_axis_off()
    xg, xd, larg, y0, haut, trou = 300, 900, 20, 118, 400, 26
    total = t.to_numpy().sum()
    ech_g = (haut - trou * (len(gauche) - 1)) / total
    ech_d = (haut - trou * (len(droite) - 1)) / total
    ech = min(ech_g, ech_d)
    # positions des nœuds
    pos_g, y = {}, y0
    for o in gauche:
        pos_g[o] = y
        y += t.loc[o].sum() * ech + trou
    pos_d, y = {}, y0
    for o in droite:
        pos_d[o] = y
        y += t[o].sum() * ech + (haut - (total * ech) - trou * 0) / max(len(droite) - 1, 1) * 0 + trou * (len(gauche) - 1) / max(len(droite) - 1, 1)
    cur_g, cur_d = dict(pos_g), dict(pos_d)
    n_coq = d.groupby("vrai").id_ind.nunique()
    for o in gauche:
        h = t.loc[o].sum() * ech
        ax.add_patch(plt.Rectangle((xg, pos_g[o]), larg, h, color=couleur(o), lw=0, zorder=3))
        ax.text(xg - 16, pos_g[o] + h / 2 - 11, o, fontsize=pt(18), fontweight="bold", ha="right", va="center", color=ENCRE)
        ax.text(xg - 16, pos_g[o] + h / 2 + 13, f"{n_coq[o]} coquillages × {m.shape[1]} essais", fontsize=pt(13.5), ha="right", va="center", color=ENCRE3)
    for o in droite:
        h = t[o].sum() * ech
        ax.add_patch(plt.Rectangle((xd, pos_d[o]), larg, h, color=couleur(o), lw=0, zorder=3))
        ax.text(xd + larg + 14, pos_d[o] + h / 2, f"lu {o}", fontsize=pt(16), ha="left", va="center", color=ENCRE2)
    for o in gauche:  # rubans : dans l'ordre des nœuds de droite pour limiter les croisements
        for q in droite:
            v = t.loc[o, q] if q in t.columns else 0
            if v == 0:
                continue
            h = v * ech
            a0, b0 = cur_g[o], cur_d[q]
            cur_g[o] += h
            cur_d[q] += h
            xa, xb, xm = xg + larg, xd, (xg + larg + xd) / 2
            chemin = Chemin([(xa, a0), (xm, a0), (xm, b0), (xb, b0), (xb, b0 + h), (xm, b0 + h), (xm, a0 + h), (xa, a0 + h), (xa, a0)],
                            [Chemin.MOVETO, Chemin.CURVE4, Chemin.CURVE4, Chemin.CURVE4, Chemin.LINETO, Chemin.CURVE4, Chemin.CURVE4, Chemin.CURVE4, Chemin.CLOSEPOLY])
            juste = o == q
            ax.add_patch(PathPatch(chemin, facecolor=teinte(couleur(o), 0.22 if juste else 0.78), edgecolor="none", zorder=1 if juste else 2))
            part = v / t.loc[o].sum()
            if juste:
                ax.text(xa + 16, a0 + h / 2, f"{int(round(part * 100))} % justes", fontsize=pt(14), va="center", color=ENCRE2, zorder=4)
    ax.text(xg + larg / 2, y0 - 28, "ordre vrai", fontsize=pt(14.5), ha="center", va="center", color=ENCRE3)
    ax.text(xd + larg / 2, y0 - 28, "ordre lu par le modèle", fontsize=pt(14.5), ha="center", va="center", color=ENCRE3)
    # à droite : les trois confusions, et qui les porte
    e = d[d.vrai != d.predit]
    flux = e.groupby(["vrai", "predit"]).size().sort_values(ascending=False)
    xt, yt = 1150, 150
    ax.text(xt, yt - 52, "Chacune tient à un ou deux coquillages", fontsize=pt(17.5), fontweight="bold", va="center", color=ENCRE)
    for (o, q), v in flux.head(3).items():
        qui = e[(e.vrai == o) & (e.predit == q)].id_ind.value_counts()
        ax.add_patch(plt.Rectangle((xt, yt - 13), 10, 60, color=teinte(couleur(o), 0.78), lw=0))
        ax.text(xt + 24, yt, f"{o} lu {q}", fontsize=pt(17), fontweight="bold", va="center", color=ENCRE)
        ax.text(xt + 24, yt + 30, f"{int(round(v / t.loc[o].sum() * 100))} % des lectures de {o} ; surtout "
                + ", ".join(f"{i.replace('_', '·')} ({int(round(n / v * 100))} %)" for i, n in qui.head(2).items()), fontsize=pt(14.5), va="center", color=ENCRE2)
        yt += 98
    reste = flux.iloc[3:].sum() / len(d)
    ax.text(xt, yt + 4, f"Toutes les autres confusions réunies : {virgule(reste * 100, 1)} % des lectures.", fontsize=pt(14.5), va="center", color=ENCRE2)
    ax.text(xt, yt + 34, "Les ormeaux (Lepetellida) ne sont presque jamais pris pour autre chose ;", fontsize=pt(14.5), va="center", color=ENCRE2)
    ax.text(xt, yt + 58, "l'inverse arrive : un Trochida du lot 20 est lu ormeau.", fontsize=pt(14.5), va="center", color=ENCRE2)
    ax.text(40, H - 40, "Ruban pâle : lecture juste ; ruban plein : lecture fausse, à la couleur de l'ordre vrai. Épaisseur : nombre de lectures (un coquillage lu par un essai).",
            fontsize=pt(13.5), va="center", color=ENCRE3)
    ax.text(40, H - 16, "Veneroida n'apparaît qu'à droite : tous ses coquillages sont dans le lot 11, il ne peut pas être évalué par lot, mais le modèle peut le répondre. "
            "Essais non indépendants (voir le mur des essais).", fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "confusions")


# ------------------------------------------------------------------ 13. ce que nous demanderions à l'atelier
CONSIGNES = [
    ("Plusieurs lots par taxon", ["Les erreurs tombent là où un seul autre lot porte l'ordre ;", "le score monte encore au dernier lot ajouté."],
     "R504–R521 · mur des essais"),
    ("Des lots qui mêlent les taxons", ["Chaque lot recentré sur sa moyenne : retour au hasard.", "Le seul lot mêlé est notre unique contrôle lot / taxon."],
     "R889, R891 · R54 (lot 20)"),
    ("La même exposition d'un lot à l'autre", ["Images éclaircies de moitié : l'ordre tombe au hasard (0,33).", "Modèle appris aussi sur des copies modifiées : 0,79."],
     "R930, R931 · écart apparié net"),
    ("La même mise au point", ["Flou ajouté au test : lu « plus ormeau », un coquillage perdu.", "Précaution, pas remède : à netteté égale, 20·4 reste lu ormeau."],
     "R801, R939"),
    ("Cinq zones par coquillage", ["Une seule zone : ordre nettement moins bon (0,50 à 0,64).", "À cinq zones, on retrouve les scores de la référence."],
     "R443–R466"),
    ("Commencer par le ×200", ["Classe sans erreur à ×200 avec deux réseaux différents ;", "un spectre de Fourier, sans réseau, fait 0,90 à l'ordre."],
     "R02, R865 · R362"),
]


def fig_consignes():
    """Six consignes d'acquisition pour l'atelier, chacune adossée à une mesure consignée (aucun chiffre nouveau)."""
    from matplotlib.patches import FancyBboxPatch

    from .figures_explo import CARTE, IRIS

    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, L), ax.set_ylim(H, 0), ax.set_axis_off()
    lc, hc, mx, my, x0, y0 = 508, 232, 30, 28, 40, 46
    for k, (titre, lignes, preuve) in enumerate(CONSIGNES):
        x, y = x0 + (k % 3) * (lc + mx), y0 + (k // 3) * (hc + my)
        ax.add_patch(FancyBboxPatch((x, y), lc, hc, boxstyle="round,pad=0,rounding_size=14", facecolor=CARTE, edgecolor=BORD, lw=1.2, zorder=1))
        g = np.linspace(0, 1, 64)[None, :]
        ax.imshow(g, extent=(x + 22, x + lc - 22, y + 5, y + 1), aspect="auto", cmap=_plt().matplotlib.colors.LinearSegmentedColormap.from_list(
            "c", [IRIS[k % 5], IRIS[(k + 1) % 5]]), zorder=2)
        ax.plot([x + 44], [y + 52], "o", ms=30, color=IRIS[k % 5], mec="none", zorder=2)
        ax.text(x + 44, y + 53, str(k + 1), fontsize=pt(19), fontweight="bold", ha="center", va="center", color=ENCRE, zorder=3)
        ax.text(x + 78, y + 53, titre, fontsize=pt(19.5), fontweight="bold", va="center", color=ENCRE, zorder=3)
        for i, l in enumerate(lignes):
            ax.text(x + 28, y + 108 + i * 30, l, fontsize=pt(15.2), va="center", color=ENCRE2, zorder=3)
        ax.text(x + 28, y + hc - 30, preuve, fontsize=pt(13.5), va="center", color=ENCRE3, zorder=3)
    ax.text(40, H - 18, "Leçons de 27 coquillages et 13 lots : des consignes à éprouver sur de nouveaux lots, pas des règles générales. Chaque ligne renvoie à memory/RESULTS.md.",
            fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "consignes")


# ------------------------------------------------------------------ 14. le collier : tous les essais, une perle chacun
FAMILLES = [  # (clé, couleur, libellé) ; couleurs validées deux à deux (daltonisme compris), le gris est le fond neutre
    ("variante", "#A8A294", "DINOv2-B, autres réglages (couche, grossissement, découpage)"),
    ("autre", "#2C7FB8", "Autre réseau, texture ou fusion"),
    ("classifieur", "#B7791F", "Autre classifieur ou correction"),
    ("reduit", ROSE, "Données réduites exprès (zones, lots)"),
]


def famille(features: str, classifieur: str) -> str:
    if re.search(r"-k\d+-t\d+|-lots\d+", features):
        return "reduit"
    if classifieur != "logreg C=1" and "fusion" not in classifieur:
        return "classifieur"
    if features.startswith("[") or "fusion" in classifieur or not features.startswith("dinov2reg-b "):
        return "autre"
    return "variante"


def fig_collier():
    """Tous les essais évalués par lot sur les images d'origine, une perle par essai, rangés par score. Lecture : les essais
    s'entassent sur le score de la référence ; la traîne basse est faite des essais où l'on a retiré des données exprès.
    Rien n'est recalculé : scores de RESULTS. Les comptes affichés sont de simples décomptes de lignes."""
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, L), ax.set_ylim(H, 0), ax.set_axis_off()
    r = resultats()
    r = r[(r.split == "lot") & ~r.classifieur.str.contains("perturb")].copy()
    r["fam"] = [famille(f, c) for f, c in zip(r.features, r.classifieur)]
    rang = {k: i for i, (k, _, _) in enumerate(FAMILLES)}
    coul = {k: c for k, c, _ in FAMILLES}
    x0, x1, v0, v1 = 300, 1610, 0.30, 1.00
    X = lambda v: x0 + (v - v0) / (v1 - v0) * (x1 - x0)
    d, par = 6.3, 3  # diamètre d'une perle (px), perles par rangée dans un centième
    bases = {"classe": 258, "ordre": 512}
    for niveau, nom, hasard in (("classe", "Classe", 0.50), ("ordre", "Ordre", 0.33)):
        t = r[r.niveau == niveau]
        ref = t[t.id == ID_REF[niveau]].iloc[0]
        yb = bases[niveau]
        haut = yb - 205
        ax.fill_between([X(ref.bas), X(ref.haut)], haut, yb, color=teinte("#6B4FD8", 0.07), lw=0, zorder=0.6)
        ax.text(X(ref.bas) + 6, haut + 12, "intervalle à 95 % de la référence", fontsize=pt(12.5), va="center", color="#6B4FD8")
        ax.plot([x0 - 6, x1 + 6], [yb, yb], color=BORD, lw=1.2, zorder=1)
        for v in np.arange(0.3, 1.001, 0.1):
            ax.plot([X(v), X(v)], [yb, yb + 5], color=ENCRE3, lw=0.8)
            ax.text(X(v), yb + 17, virgule(v, 1), fontsize=pt(12.5), ha="center", va="center", color=ENCRE3)
        ax.plot([X(hasard), X(hasard)], [yb - 60, yb], color=ENCRE3, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.text(X(hasard) + 6, yb - 52, "hasard", fontsize=pt(12.5), va="center", color=ENCRE3)
        for bal, g in t.groupby("bal"):
            g = g.assign(k=g.fam.map(rang), r=(g.id != ref.id)).sort_values(["r", "k", "id"])
            for i, (_, e) in enumerate(g.iterrows()):
                x = X(bal) + (i % par - (par - 1) / 2) * d
                y = yb - d / 2 - 1 - (i // par) * d
                est_ref = e.id == ref.id
                ax.plot([x], [y], "o", ms=d * 0.72 * (1.25 if est_ref else 1), color="#6B4FD8" if est_ref else coul[e.fam],
                        mec=ENCRE if est_ref else FOND, mew=1.1 if est_ref else 0.35, zorder=4 if est_ref else 3)
                ax.plot([x - d * 0.17], [y - d * 0.17], "o", ms=d * 0.17, color="white", alpha=0.75, mec="none", zorder=5)
            if len(g) >= 20:
                ax.text(X(bal), yb - d / 2 - 1 - ((len(g) - 1) // par + 1) * d - 4, str(len(g)), fontsize=pt(12.5), ha="center", va="center", color=ENCRE2)
        au_dessus, egal = int((t.bal > ref.bal).sum()), int((t.bal == ref.bal).sum()) - 1
        dans = int(round(((t.bal >= ref.bas) & (t.bal <= ref.haut)).mean() * 100))
        ax.text(40, haut + 22, nom, fontsize=pt(23), fontweight="bold", va="center", color=ENCRE)
        ax.text(40, haut + 54, f"{len(t)} essais", fontsize=pt(15.5), va="center", color=ENCRE2)
        ax.text(40, haut + 96, f"{dans} %", fontsize=pt(26), fontweight="bold", va="center", color="#6B4FD8")
        ax.text(40, haut + 126, "dans l'intervalle", fontsize=pt(14), va="center", color=ENCRE2)
        ax.text(40, haut + 146, "de la référence", fontsize=pt(14), va="center", color=ENCRE2)
        ax.text(40, haut + 178, f"{au_dessus} au-dessus, {egal} à égalité", fontsize=pt(13.5), va="center", color=ENCRE3)
        ax.text(40, haut + 198, "aucun écart apparié net", fontsize=pt(13.5), va="center", color=ENCRE3)
        ax.plot([X(ref.bal)], [yb + 33], marker="^", ms=7.5, color="#6B4FD8", mec="none")
        ax.text(X(ref.bal) + 10, yb + 34, f"référence : {virgule(ref.bal)}", fontsize=pt(13), va="center", color="#6B4FD8", fontweight="bold")
    xl = 300
    for k, c, lib in FAMILLES:
        ax.plot([xl], [578], "o", ms=8.5, color=c, mec=FOND, mew=0.5)
        ax.text(xl + 12, 578, lib, fontsize=pt(13.2), va="center", color=ENCRE2)
        xl += 46 + len(lib) * 7.3
    ax.text(40, H - 16, "Une perle : un essai, un lot entier tenu à l'écart, images d'origine (memory/RESULTS.md). Les essais partagent souvent la même "
            "description : ils ne sont pas indépendants. Prendre le meilleur après coup serait régler sur les lots de test.",
            fontsize=pt(13), va="center", color=ENCRE3)
    return enregistrer(fig, "collier")


# ------------------------------------------------------------------ 15. les trois erreurs d'ordre et leurs voisins
def fig_netegale():
    """Le test décisif de l'hypothèse « mise au point » (R939, règle écrite avant dans DECISIONS, sam 00h29).
    À gauche, ce que fait l'égalisation sur trois tuiles d'exemple (même calcul que features.pre_netegale, appliqué aux tuiles
    de l'exploration). À droite, la probabilité « ormeau » des 13 coquillages qui n'en sont pas, avant (R56) et après (R939).
    Lancer avec KMP_DUPLICATE_LIB_OK=TRUE sous Anaconda/Windows (features importe torch)."""
    from PIL import Image

    from ..micro.features import NETTETE_CIBLE, _gris01, _nettete, pre_netegale
    from .figures_explo import EXPLO, boite, toile

    lire = lambda r: pd.read_csv(Path("reports") / "preds" / f"{r}.csv", dtype={"id_ind": str})
    a, b = lire(ID_REF["ordre"]), lire("R939")
    d = a[a.evalue & (a.vrai != "Lepetellida")][["id_ind", "vrai", "p_Lepetellida"]].merge(
        b[["id_ind", "p_Lepetellida"]], on="id_ind", suffixes=("_ref", "_egal")).sort_values("p_Lepetellida_ref").reset_index(drop=True)
    L, H = 1664, 600
    plt, fig, ax = toile(L, H)
    filet(fig)
    # 1. ce que fait l'égalisation
    ax.text(44, 40, "Ce que fait l'égalisation", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    T, xa, xb, y0, pas = 130, 232, 232 + 130 + 56, 92, 156
    ax.text(xa + T / 2, 74, "avant", fontsize=pt(15.5), color=ENCRE3, ha="center", va="center")
    ax.text(xb + T / 2, 74, "après", fontsize=pt(15.5), color=ENCRE3, ha="center", va="center")
    for k, (i, ordre, texte) in enumerate((("7_2", "Trochida", "le plus net"), ("17_1", "Lepetellida", "un ormeau"), ("20_4", "Trochida", "l'erreur"))):
        y = y0 + k * pas
        t = np.asarray(Image.open(EXPLO / "tuiles" / f"etudiants_{i}_200x1500.jpg").convert("RGB"))
        u = pre_netegale(t)
        ax.plot([54], [y + 22], "o", ms=13, color=couleur(ordre))
        ax.text(74, y + 22, i.replace("_", "·"), fontsize=pt(19), fontweight="bold", va="center", color=ENCRE)
        ax.text(44, y + 54, texte, fontsize=pt(15.5), va="center", color=ENCRE2)
        for x, img in ((xa, t), (xb, u)):
            h = ax.imshow(img, extent=(x, x + T, y + T, y), zorder=1, interpolation="lanczos")
            h.set_clip_path(boite(ax, x, y, T, T, fc="none", ec="none", r=10))
            n = _nettete(_gris01(img))
            ax.text(x + T + 8, y + T - 10, virgule(n).replace("-", "−"), fontsize=pt(14.5), color=ENCRE2, va="center", rotation=0)
        ax.annotate("", (xb - 10, y + T / 2), (xa + T + 10, y + T / 2), arrowprops=dict(arrowstyle="->", color=BORD, lw=2))
        if (t == u).all():
            ax.text(xb + T / 2, y + T + 15, "inchangée", fontsize=pt(14), color=ENCRE3, ha="center", va="center")
    ax.text(44, H - 16, f"Chiffres : netteté de la tuile (cible {virgule(NETTETE_CIBLE, 1).replace('-', '−')}). Une tuile par coquillage, à ×1500.", fontsize=pt(13.5), color=ENCRE3, va="center")
    # 2. probabilité « ormeau » avant / après
    x0, x1, yh, yb = 800, 1560, 132, 512
    X = lambda v: x0 + v * (x1 - x0)
    ax.text(x0 - 130, 40, "Probabilité « ormeau » des 13 coquillages qui n'en sont pas", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    boite(ax, X(0.7), yh - 34, X(1.0) - X(0.7), yb - yh + 44, fc=teinte(ROSE, 0.10), ec="none", r=8, zorder=0)
    boite(ax, X(0.0), yh - 34, X(0.5) - X(0.0), yb - yh + 44, fc=teinte(SARCELLE, 0.08), ec="none", r=8, zorder=0)
    ax.text(X(0.25), yh - 50, "20·4 ici : hypothèse soutenue", fontsize=pt(15), color=SARCELLE, ha="center", va="center")
    ax.text(X(0.85), yh - 50, "20·4 ici : abandonnée", fontsize=pt(15), color=ROSE, ha="center", va="center")
    ax.text(X(0.6), yh - 50, "rien à dire", fontsize=pt(15), color=ENCRE3, ha="center", va="center")
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        ax.plot([X(v), X(v)], [yh - 34, yb + 10], color=GRILLE, lw=1, zorder=0.5)
        ax.text(X(v), yb + 28, virgule(v), fontsize=pt(15), color=ENCRE3, ha="center", va="center")
    pas_y = (yb - yh) / (len(d) - 1)
    for k, x in d.iterrows():
        y = yb - k * pas_y
        gras = x.id_ind == "20_4"
        ax.text(x0 - 22, y, x.id_ind.replace("_", "·"), fontsize=pt(16.5 if gras else 15), fontweight="bold" if gras else "normal", ha="right", va="center", color=ENCRE)
        ax.plot([x0 - 12], [y], "o", ms=7, color=couleur(x.vrai))
        ax.plot([X(x.p_Lepetellida_ref), X(x.p_Lepetellida_egal)], [y, y], color=ENCRE if gras else BORD, lw=3 if gras else 2, zorder=2, solid_capstyle="round")
        ax.plot([X(x.p_Lepetellida_ref)], [y], "o", ms=12, mfc=FOND, mec=ENCRE2, mew=2, zorder=3)
        ax.plot([X(x.p_Lepetellida_egal)], [y], "o", ms=13, color=couleur(x.vrai), mec=FOND, mew=2, zorder=4)
        if gras:
            ax.text(X(max(x.p_Lepetellida_ref, x.p_Lepetellida_egal)) + 18, y, f"{virgule(x.p_Lepetellida_ref)} → {virgule(x.p_Lepetellida_egal)}",
                    fontsize=pt(17), fontweight="bold", va="center", color=ENCRE)
    ax.plot([x0 - 120], [H - 18], "o", ms=11, mfc=FOND, mec=ENCRE2, mew=2)
    ax.text(x0 - 104, H - 16, "images d'origine (R56)", fontsize=pt(14.5), color=ENCRE2, va="center")
    ax.plot([x0 + 150], [H - 18], "o", ms=12, color=couleur("Trochida"), mec=FOND, mew=2)
    ax.text(x0 + 166, H - 16, "netteté égalisée, à l'apprentissage comme au test (R939) · couleur : ordre vrai", fontsize=pt(14.5), color=ENCRE2, va="center")
    return enregistrer(fig, "netegale")


AVIS = {"classe": ["R42", "R46", "R50", "R54"], "ordre": ["R44", "R48", "R52", "R56"]}  # ×200, ×500, ×1500, les trois réunis
COULEUR_CLASSE = {"Bivalve": "#B7791F", "Gasteropode": "#6B4FD8"}


def fig_avis():
    """Trois grossissements, trois avis : un classifieur par grossissement (lignes déjà consignées), un coquillage par colonne.
    Quand les trois sont d'accord, la référence est juste à la classe (24 sur 24) ; ses deux erreurs sont dans les désaccords.
    Constat après coup, répliqué sur deux autres descriptions avec une règle écrite avant (reports/avis_grossissements.csv)."""
    from .figures_explo import EXPLO, boite, toile

    lire = lambda r: pd.read_csv(Path("reports") / "preds" / f"{r}.csv", dtype={"id_ind": str}).set_index("id_ind")
    c = pd.read_csv(EXPLO / "coquillages.csv", dtype={"id_ind": str})
    ids = sorted(c[c.jeu == "etudiants"].id_ind, key=lambda i: tuple(int(x) for x in i.split("_")))
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    x0, pas, saut = 250, 37.5, 9
    xs, x, lot = {}, x0, None
    for i in ids:
        if lot is not None and i.split("_")[0] != lot:
            x += saut
        xs[i], lot = x, i.split("_")[0]
        x += pas
    x_fin = x - pas
    rep = pd.read_csv(Path("reports") / "avis_grossissements.csv")
    for k, niveau in enumerate(("classe", "ordre")):
        y0 = 92 + k * 262
        P = [lire(r) for r in AVIS[niveau]]
        ref = P[3]
        ev = ref[ref.evalue.astype(bool)].index
        una = pd.Series({i: len({p.predit[i] for p in P[:3]}) == 1 for i in ev})
        faux = pd.Series({i: ref.predit[i] != ref.vrai[i] for i in ev})
        col = (lambda t: COULEUR_CLASSE.get(t, NEUTRE)) if niveau == "classe" else couleur
        ax.text(44, y0 - 44, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        rangs = [("à ×200", 0), ("à ×500", 40), ("à ×1500", 80), ("les trois réunis", 134)]
        for (nom, dy), p in zip(rangs, P):
            ax.text(x0 - 34, y0 + dy, nom, fontsize=pt(16), color=ENCRE if dy > 100 else ENCRE2, fontweight="bold" if dy > 100 else "normal", ha="right", va="center")
        ax.text(x0 - 34, y0 + 156, "(la référence)", fontsize=pt(13), color=ENCRE3, ha="right", va="center")
        ax.plot([x0 - 20, x_fin + 20], [y0 + 107, y0 + 107], color=BORD, lw=1.2)
        for i in ids:
            x = xs[i]
            if i not in ev:
                for dy in (0, 40, 80, 134):
                    ax.plot([x], [y0 + dy], "o", ms=4, color=BORD)
                continue
            if not una[i]:
                boite(ax, x - 17, y0 - 20, 34, 120, fc=PERLE, ec=ENCRE3, lw=1.2, r=10, zorder=0.5)
            for (nom, dy), p in zip(rangs, P):
                juste = p.predit[i] == p.vrai[i]
                forme = ("o" if p.predit[i] == "Bivalve" else "^") if niveau == "classe" else "o"
                ax.plot([x], [y0 + dy], forme, ms=17 if forme == "o" else 16, color=col(p.predit[i]), mec=FOND if juste else ENCRE, mew=1.5 if juste else 3, zorder=3)
            ax.text(x, y0 - 34, i.replace("_", "·"), fontsize=pt(12.5), color=ENCRE if (faux[i] or not una[i]) else ENCRE3,
                    fontweight="bold" if faux[i] else "normal", ha="center", va="center")
        # bilan à droite
        xb = x_fin + 56
        n_u, j_u, n_d, e_d = int(una.sum()), int((una & ~faux).sum()), int((~una).sum()), int((~una & faux).sum())
        ax.text(xb, y0 + 2, f"{n_u} d'accord", fontsize=pt(22), fontweight="bold", color=ENCRE, va="center")
        ax.text(xb, y0 + 34, f"{j_u} justes sur {n_u}", fontsize=pt(17), color=SARCELLE if j_u == n_u else ENCRE2, va="center")
        ax.text(xb, y0 + 86, f"{n_d} désaccords", fontsize=pt(22), fontweight="bold", color=ENCRE, va="center")
        ax.text(xb, y0 + 118, f"{e_d} erreur{'s' if e_d > 1 else ''} sur {n_d}", fontsize=pt(17), color=ROSE if e_d else ENCRE2, va="center")
        # légende des couleurs
        noms = list(COULEUR_CLASSE) if niveau == "classe" else ["Lepetellida", "Trochida", "Pteriida", "Veneroida"]
        xl = 44
        for n, t in enumerate(noms):
            forme = "^" if t == "Gasteropode" else "o"
            ax.plot([xl + 8], [y0 + 4 + n * 27], forme, ms=11, color=col(t), mec="none")
            ax.text(xl + 24, y0 + 5 + n * 27, {"Gasteropode": "gastéropode", "Bivalve": "bivalve", "Lepetellida": "ormeaux"}.get(t, t), fontsize=pt(13.5), color=ENCRE2, va="center")
    ax.plot([52], [H - 44], "o", ms=14, color=NEUTRE, mec=ENCRE, mew=3)
    ax.text(70, H - 43, "cerné : lecture fausse", fontsize=pt(14), color=ENCRE2, va="center")
    boite(ax, 262, H - 56, 26, 26, fc=PERLE, ec=ENCRE3, lw=1.2, r=8)
    ax.text(298, H - 43, "encadré : les trois grossissements ne sont pas d'accord", fontsize=pt(14), color=ENCRE2, va="center")
    ax.text(760, H - 43, "petit point : taxon d'un seul lot, non compté", fontsize=pt(14), color=ENCRE2, va="center")
    cl = rep[rep.niveau == "classe"]
    ax.text(44, H - 15, f"Sur trois descriptions (classe) : {int(cl.err_una.sum())} erreurs sur {int(cl.unanimes.sum())} quand les trois grossissements sont d'accord, "
            f"{int(cl.err_des.sum())} sur {int(cl.desacc.sum())} sinon. Constat fait après coup sur 27 coquillages : un signal à éprouver, pas une règle.",
            fontsize=pt(14), color=ENCRE3, va="center")
    return enregistrer(fig, "avis")


def fig_arbres():
    """L'arbre des biologistes face à l'arbre des images. À gauche la taxonomie des 27 coquillages étiquetés (classe, ordre,
    famille quand elle est connue) ; à droite le regroupement hiérarchique de leurs descriptions moyennes (lien moyen sur
    1 − cosinus, reports/explo/similarite.csv), sans aucune étiquette. Un ruban par coquillage. Exploration : aucun score."""
    from PIL import Image
    from scipy.cluster.hierarchy import linkage, to_tree
    from scipy.spatial.distance import squareform

    from .figures_explo import EXPLO, boite, toile

    sim = pd.read_csv(EXPLO / "similarite.csv", index_col=0)
    c = pd.read_csv(EXPLO / "coquillages.csv", dtype={"id_ind": str})
    c = c[c.jeu == "etudiants"].assign(cle="etudiants:" + c.id_ind, _cl=(c.classe != "Bivalve").astype(int))
    c["_fam"] = c.famille.where(c.famille != "Inconnu", "")
    c = c.sort_values(["_cl", "ordre", "_fam", "lot", "id_ind"]).set_index("cle")
    n = len(c)
    S = sim.loc[c.index, c.index].values
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    y0, pas = 78, 18.6
    yg = {k: y0 + i * pas for i, k in enumerate(c.index)}  # rang à gauche : ordre taxonomique
    # --- arbre des images : feuilles ordonnées pour croiser le moins possible (barycentre des rangs de gauche)
    D = 1 - S
    np.fill_diagonal(D, 0)
    racine = to_tree(linkage(squareform((D + D.T) / 2, checks=False), "average"))
    rang = {i: r for r, i in enumerate(range(n))}

    def feuilles(nd):
        return [nd.id] if nd.is_leaf() else feuilles(nd.left) + feuilles(nd.right)

    def ordonner(nd):
        if nd.is_leaf():
            return [nd.id]
        g, d = ordonner(nd.left), ordonner(nd.right)
        return g + d if np.mean([rang[i] for i in g]) <= np.mean([rang[i] for i in d]) else d + g

    ordre_d = ordonner(racine)
    yd = {i: y0 + r * pas for r, i in enumerate(ordre_d)}
    xa, xb = 1180, 1610  # feuilles à gauche (xa), racine à droite (xb)
    hmax = racine.dist
    X = lambda h: xa + (xb - xa) * h / hmax

    def tracer(nd):
        if nd.is_leaf():
            return yd[nd.id]
        ya, yb = tracer(nd.left), tracer(nd.right)
        for fils, y in ((nd.left, ya), (nd.right, yb)):
            ax.plot([X(fils.dist), X(nd.dist)], [y, y], color=ENCRE2, lw=1.6, solid_capstyle="round")
        ax.plot([X(nd.dist), X(nd.dist)], [ya, yb], color=ENCRE2, lw=1.6, solid_capstyle="round")
        return (ya + yb) / 2

    tracer(racine)
    # --- arbre des biologistes : classe > ordre > famille connue
    xc, xo, xf, xl = 70, 200, 345, 470
    ax.plot([xc - 26, xc - 26], [np.mean([yg[k] for k in c.index[c._cl == 0]]), np.mean([yg[k] for k in c.index[c._cl == 1]])], color=ENCRE2, lw=1.6)
    for cl, gc in c.groupby("_cl", sort=False):
        ys = [yg[k] for k in gc.index]
        ym = np.mean(ys)
        ax.plot([xc - 26, xc], [ym, ym], color=ENCRE2, lw=1.6)
        yos = []
        for od, go in gc.groupby("ordre", sort=False):
            yo = np.mean([yg[k] for k in go.index])
            yos.append(yo)
            ax.plot([xc, xo], [yo, yo], color=couleur(od), lw=2.4, solid_capstyle="round")
            yfs = []
            for fam, gf in go.groupby("_fam", sort=False):
                if fam:
                    yf = np.mean([yg[k] for k in gf.index])
                    yfs.append(yf)
                    ax.plot([xo, xf], [yf, yf], color=couleur(od), lw=2.4, solid_capstyle="round")
                    ax.plot([xf, xf], [yg[gf.index[0]], yg[gf.index[-1]]], color=couleur(od), lw=2.4, solid_capstyle="round")
                    for k in gf.index:
                        ax.plot([xf, xl], [yg[k], yg[k]], color=couleur(od), lw=2.4, solid_capstyle="round")
                    ax.text(xo + 10, yf, fam, fontsize=pt(11.5), color=ENCRE3, va="center", style="italic", bbox=dict(fc=FOND, ec="none", pad=1.5), zorder=4)
                else:
                    for k in gf.index:
                        yfs.append(yg[k])
                        ax.plot([xo, xl], [yg[k], yg[k]], color=couleur(od), lw=2.4, solid_capstyle="round")
            ax.plot([xo, xo], [min(yfs), max(yfs)], color=couleur(od), lw=2.4, solid_capstyle="round")
            ax.text(xc + 10, yo, {"Lepetellida": "Lepetellida"}.get(od, od), fontsize=pt(12.5), fontweight="bold", color=ENCRE, va="center", bbox=dict(fc=FOND, ec="none", pad=1.5), zorder=4)
        ax.plot([xc, xc], [min(yos), max(yos)], color=ENCRE2, lw=1.6)
        ax.text(xc - 38, ym, NOM_CLASSE_PLURIEL[cl], fontsize=pt(14), fontweight="bold", color=ENCRE, va="center", ha="center", rotation=90)
    # --- rubans et vignettes
    from matplotlib.path import Path as Chemin
    from matplotlib.patches import PathPatch

    xr0, xr1, T = xl + 96, xa - 96, 17
    pr = pd.read_csv(Path("reports") / "preds" / f"{ID_REF['ordre']}.csv", dtype={"id_ind": str})
    erreurs = set(pr[pr.evalue & (pr.vrai != pr.predit)].id_ind)
    for i, k in enumerate(c.index):
        a, b, od = yg[k], yd[i], c.ordre[k]
        faux = c.id_ind[k] in erreurs
        ax.add_patch(PathPatch(Chemin([(xr0, a), ((xr0 + xr1) / 2, a), ((xr0 + xr1) / 2, b), (xr1, b)], [1, 4, 4, 4]), fc="none", ec=couleur(od),
                               lw=5 if faux else 3, alpha=1 if faux else 0.45, capstyle="round", zorder=2 if faux else 1))
        for x, y, cote in ((xl + 8, a, "g"), (xa - 8 - T, b, "d")):
            f = EXPLO / "tuiles" / f"etudiants_{c.id_ind[k]}_200x200.jpg"
            if f.exists():
                h = ax.imshow(np.asarray(Image.open(f).convert("RGB")), extent=(x, x + T, y + T / 2, y - T / 2), zorder=3, interpolation="lanczos")
                h.set_clip_path(boite(ax, x, y - T / 2, T, T, fc="none", ec="none", r=4))
            xt = x + T + 8 if cote == "g" else x - 8
            ax.text(xt, y, c.id_ind[k].replace("_", "·"), fontsize=pt(13.5 if faux else 12.5), fontweight="bold" if faux else "normal", color=ENCRE, va="center", ha="left" if cote == "g" else "right")
    ax.text(44, 40, "L'arbre des biologistes", fontsize=pt(20), fontweight="bold", color=ENCRE, va="center")
    ax.text(xb, 40, "L'arbre des images, sans étiquette", fontsize=pt(20), fontweight="bold", color=ENCRE, va="center", ha="right")
    ax.text((xr0 + xr1) / 2, 34, "un ruban par coquillage", fontsize=pt(15), color=ENCRE3, va="center", ha="center")
    ax.text((xr0 + xr1) / 2, 56, "en gras : les trois erreurs d'ordre de la référence", fontsize=pt(13.5), color=ENCRE2, va="center", ha="center")
    # --- ce que disent les nombres (paires de coquillages de lots différents)
    lot, cl, od = c.lot.values, c.classe.values, c.ordre.values
    iu = np.triu_indices(n, 1)
    autre_lot = (lot[:, None] != lot[None, :])[iu]
    meme_o, meme_c = (od[:, None] == od[None, :])[iu], (cl[:, None] == cl[None, :])[iu]
    m = lambda masque: virgule(float(S[iu][masque].mean())).replace("-", "−")
    ax.text(44, H - 18, f"Ressemblance moyenne entre deux coquillages : même lot {m(~autre_lot)} · lots différents, même ordre {m(autre_lot & meme_o)} · "
            f"même classe, autre ordre {m(autre_lot & meme_c & ~meme_o)} · autre classe {m(autre_lot & ~meme_c)}.  Vignettes : tuile typique à ×200.",
            fontsize=pt(14), color=ENCRE3, va="center")
    return enregistrer(fig, "arbres")


NOM_CLASSE_PLURIEL = {0: "BIVALVES", 1: "GASTÉROPODES"}


def fig_puissance():
    """Ce que le juge peut voir : écart apparié avec la référence quand on change la réponse de k coquillages
    (reports/puissance_juge.csv, `python -m nacre.eval.puissance`). À droite du zéro on corrige des erreurs de la référence,
    à gauche on fausse des coquillages qu'elle lit juste. Un écart n'est « net » que si son intervalle exclut 0."""
    from .figures_explo import boite, toile

    d = pd.read_csv(Path("reports") / "puissance_juge.csv")
    L, H = 1664, 560
    plt, fig, ax = toile(L, H)
    filet(fig)
    for k, niveau in enumerate(("classe", "ordre")):
        g = d[d.niveau == niveau].set_index("coquillages_changes")
        xg, xd, yh, yb = 150 + k * 790, 150 + k * 790 + 640, 120, 430
        X = lambda c: xg + (c + 6) * (xd - xg) / 9
        Y = lambda v: yb - (v + 0.6) * (yb - yh) / 1.0
        ax.text(xg - 60, 46, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(xg + 80 + (20 if niveau == "classe" else 0), 47, f"{int(g.n.iloc[0])} coquillages notés · la référence en lit {int(g.erreurs_reference.iloc[0])} faux",
                fontsize=pt(15.5), color=ENCRE2, va="center")
        for v in (-0.6, -0.4, -0.2, 0, 0.2, 0.4):
            ax.plot([xg - 20, xd + 20], [Y(v), Y(v)], color=ENCRE2 if v == 0 else GRILLE, lw=1.6 if v == 0 else 1, zorder=0.5)
            ax.text(xg - 30, Y(v), ("+" if v > 0 else "") + virgule(v, 1).replace("-", "−"), fontsize=pt(14), color=ENCRE3, ha="right", va="center")
        ax.plot([X(0)], [Y(0)], "o", ms=13, color=ENCRE, zorder=4)
        ax.text(X(0), Y(0) - 26, "référence", fontsize=pt(14), color=ENCRE, ha="center", va="center", fontweight="bold")
        for c, r in g.iterrows():
            net = r.part_nette >= 0.95
            coul = ROSE if net else (teinte(ROSE, 0.55) if r.part_nette > 0.05 else NEUTRE)
            ax.plot([X(c), X(c)], [Y(r.ic_bas), Y(r.ic_haut)], color=coul, lw=5, solid_capstyle="round", zorder=2)
            ax.plot([X(c)], [Y(r.difference)], "o", ms=13, color=coul, mec=FOND, mew=2, zorder=3)
            ax.text(X(c), yb + 30, ("+" if c > 0 else "−") + str(abs(int(c))), fontsize=pt(15.5), color=ENCRE, ha="center", va="center", fontweight="bold" if net else "normal")
            ax.text(X(c), yb + 56, f"{round(100 * r.part_nette)} %", fontsize=pt(13.5), color=ROSE if net else ENCRE3, ha="center", va="center")
        ax.text(xg - 34, yb + 30, "coquillages", fontsize=pt(13), color=ENCRE3, ha="right", va="center")
        ax.text(xg - 34, yb + 56, "écart net", fontsize=pt(13), color=ENCRE3, ha="right", va="center")
        ax.text((X(-6) + X(-1)) / 2, yh - 26, "on fausse des coquillages lus juste", fontsize=pt(14), color=ENCRE3, ha="center", va="center")
        kmax = int(g.index.max())
        ax.text((X(1) + X(kmax)) / 2, yh - 26, "on corrige ses erreurs", fontsize=pt(14), color=ENCRE3, ha="center", va="center")
        ax.text(X(kmax), Y(g.ic_haut[kmax]) - 16, "toutes", fontsize=pt(13), color=ENCRE2, ha="center", va="center")
    ax.text(44, H - 44, "Barre : intervalle à 95 % de l'écart apparié (bootstrap sur les coquillages, comme dans toutes nos comparaisons). « Écart net » : part des simulations où l'intervalle exclut 0.",
            fontsize=pt(14), color=ENCRE3, va="center")
    ax.text(44, H - 18, "Avec ce critère, il faut au moins quatre coquillages d'écart. La référence n'a que deux et trois erreurs : aucune option ne pouvait être déclarée nettement meilleure.",
            fontsize=pt(14.5), color=ENCRE, va="center", fontweight="bold")
    return enregistrer(fig, "puissance")


def fig_brier():
    """Second regard, plus sensible : écart de score de Brier avec la référence, une barre par essai, du meilleur au moins bon
    (reports/comparaisons_brier.csv, `python -m nacre.eval.brier`). Sous l'axe, où tombent les essais « ×200 seul »."""
    from .figures_explo import toile

    d = pd.read_csv(Path("reports") / "comparaisons_brier.csv").dropna(subset=["brier"])
    d = d[~d.tout_ou_rien.astype(bool)]
    L, H = 1664, 600
    plt, fig, ax = toile(L, H)
    filet(fig)
    for k, niveau in enumerate(("classe", "ordre")):
        g = d[d.niveau == niveau].sort_values("difference").reset_index(drop=True)
        xg, xd, yh, yb = 230 + k * 760, 230 + k * 760 + 630, 110, 420
        X = lambda i: xg + i * (xd - xg) / (len(g) - 1)
        haut, bas = -0.2, 0.32
        Y = lambda v: yh + (np.clip(v, haut, bas) - haut) * (yb - yh) / (bas - haut)  # vers le bas : moins bon
        mieux, pire = g[g.net & (g.difference < 0)], g[g.net & (g.difference > 0)]
        ax.text(xg - 150, 44, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(xg - 10, 45, f"{len(g)} essais par lot · Brier de la référence : {virgule(g.brier_ref.iloc[0])}", fontsize=pt(15.5), color=ENCRE2, va="center")
        for v in (-0.2, -0.1, 0, 0.1, 0.2, 0.3):
            ax.plot([xg - 12, xd + 12], [Y(v), Y(v)], color=ENCRE2 if v == 0 else GRILLE, lw=1.6 if v == 0 else 1, zorder=0.5)
            ax.text(xg - 22, Y(v), ("+" if v > 0 else "") + virgule(v, 1).replace("-", "−"), fontsize=pt(13.5), color=ENCRE3, ha="right", va="center")
        for i, r in g.iterrows():
            coul = SARCELLE if (r.net and r.difference < 0) else ROSE if r.net else NEUTRE
            ax.plot([X(i), X(i)], [Y(r.ic_bas), Y(r.ic_haut)], color=coul, lw=1.6, alpha=0.95 if r.net else 0.45, zorder=1.5 if r.net else 1, solid_capstyle="round")
            ax.plot([X(i)], [Y(r.difference)], "o", ms=3.6, color=coul, zorder=3)
        ax.text(xg + 6, yh - 22, f"{len(mieux)} nettement mieux ({round(100 * len(mieux) / len(g))} %)", fontsize=pt(16), fontweight="bold", color=SARCELLE, va="center")
        ax.text(xd - 6, yb + 22, f"{len(pire)} nettement moins bien ({round(100 * len(pire) / len(g))} %)", fontsize=pt(16), fontweight="bold", color=ROSE, va="center", ha="right")
        ax.text(xg - 70, yh - 4, "mieux", fontsize=pt(13), color=ENCRE3, va="center", rotation=90)
        ax.text(xg - 70, yb - 14, "moins bien", fontsize=pt(13), color=ENCRE3, va="center", rotation=90)
        # sous l'axe : où tombent deux familles d'essais
        for n, (nom, motif) in enumerate((("×200 seul", r"x200x200$"), ("les trois réunis", r"xtous$"))):
            y = yb + 62 + n * 34
            ax.plot([xg, xd], [y, y], color=PERLE, lw=14, solid_capstyle="round", zorder=0.5)
            m = g.features.str.contains(motif)
            for i in g.index[m]:
                ax.plot([X(i), X(i)], [y - 9, y + 9], color=ENCRE if n == 0 else ENCRE3, lw=1.6, zorder=2)
            ax.text(xg - 14, y, nom, fontsize=pt(13.5), color=ENCRE2, ha="right", va="center")
    ax.text(44, H - 42, "Score de Brier : carré de l'écart entre les probabilités données et la bonne réponse, par coquillage (0 = parfait). Barre : intervalle à 95 % de l'écart avec la référence (apparié).",
            fontsize=pt(14), color=ENCRE3, va="center")
    ax.text(44, H - 17, "Environ 5 % d'écarts nets sont attendus par hasard. Règle écrite avant : pas de signal sans une même famille d'options aux deux niveaux. La référence ne change pas.",
            fontsize=pt(14), color=ENCRE3, va="center")
    return enregistrer(fig, "brier")


def fig_voisins():
    """Les trois coquillages que la référence lit faux à l'ordre (R56), chacun à côté de son plus proche voisin du bon ordre et de
    son plus proche voisin de l'ordre lu, cherchés hors de son lot. Ressemblance : cosinus entre descriptions moyennes centrées
    (reports/explo/similarite.csv). Exploration descriptive : aucun score, rien n'est réglé là-dessus."""
    from PIL import Image

    from .figures_explo import EXPLO, boite, toile

    sim = pd.read_csv(EXPLO / "similarite.csv", index_col=0)
    c = pd.read_csv(EXPLO / "coquillages.csv", dtype={"id_ind": str})
    c = c[c.jeu == "etudiants"].assign(cle="etudiants:" + c.id_ind).set_index("cle")
    p = pd.read_csv(Path("reports") / "preds" / f"{ID_REF['ordre']}.csv", dtype={"id_ind": str})
    p = p[p.evalue & (p.vrai != p.predit)].sort_values("id_ind", key=lambda v: v.map(lambda i: tuple(int(x) for x in i.split("_"))))
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    T, gap, y0, pas = 122, 5, 86, 172
    larg = 3 * T + 2 * gap
    xs = [250, 250 + larg + 106, 250 + 2 * (larg + 106)]
    for x, t, coul in zip(xs, ("Le coquillage lu faux", "Son plus proche voisin du bon ordre", "Son plus proche voisin de l'ordre lu"), (ENCRE, ENCRE2, ROSE)):
        ax.text(x, 46, t, fontsize=pt(17.5), fontweight="bold", va="center", color=coul)
    for n, g in enumerate(("×200", "×500", "×1500")):
        ax.text(xs[0] + n * (T + gap) + T / 2, 70, g, fontsize=pt(12.5), ha="center", va="center", color=ENCRE3)

    def planche(x, y, ident, cadre=None):
        for n, g in enumerate(("200x200", "200x500", "200x1500")):
            f = EXPLO / "tuiles" / f"etudiants_{ident}_{g}.jpg"
            xt = x + n * (T + gap)
            if f.exists():
                h = ax.imshow(np.asarray(Image.open(f).convert("RGB")), extent=(xt, xt + T, y + T, y), zorder=1, interpolation="lanczos")
                h.set_clip_path(boite(ax, xt, y, T, T, fc="none", ec="none", r=8))
        if cadre:
            boite(ax, x - 4, y - 4, larg + 8, T + 8, fc="none", ec=cadre, lw=2.4, r=11, zorder=3)

    def legende(x, y, ident, valeur=None, coul=ENCRE2):
        o = c.loc["etudiants:" + ident, "ordre"]
        ax.plot([x + 7], [y], "o", ms=9, color=couleur(o), mec=FOND, mew=0.6)
        ax.text(x + 20, y, f"{ident.replace('_', '·')} · {o}", fontsize=pt(14.5), va="center", color=ENCRE)
        if valeur is not None:
            ax.text(x + larg, y, f"ressemblance {virgule(valeur)}", fontsize=pt(14.5), va="center", ha="right", color=coul, fontweight="bold")

    for k, (_, e) in enumerate(p.iterrows()):
        y = y0 + k * pas
        cle = "etudiants:" + e.id_ind
        autres = c[c.lot != c.loc[cle, "lot"]]
        s = sim.loc[cle, autres.index]
        bon, lu = s[autres.ordre == e.vrai].idxmax(), s[autres.ordre == e.predit].idxmax()
        ax.text(40, y + 30, e.id_ind.replace("_", "·"), fontsize=pt(30), fontweight="bold", va="center", color=ENCRE)
        ax.text(40, y + 70, e.vrai, fontsize=pt(15.5), va="center", color=ENCRE2)
        ax.text(40, y + 94, "lu " + e.predit, fontsize=pt(15.5), va="center", color=ROSE, fontweight="bold")
        planche(xs[0], y, e.id_ind, cadre=ENCRE)
        planche(xs[1], y, bon.split(":")[1])
        planche(xs[2], y, lu.split(":")[1], cadre=ROSE)
        legende(xs[0], y + T + 20, e.id_ind)
        legende(xs[1], y + T + 20, bon.split(":")[1], s[bon])
        legende(xs[2], y + T + 20, lu.split(":")[1], s[lu], ROSE)
    ax.text(40, H - 16, "Voisins cherchés hors du lot du coquillage, parmi les 27 coquillages étiquetés. Ressemblance : cosinus entre descriptions moyennes "
            "centrées, de −1 à 1. Une tuile typique par grossissement. Description, pas un score.", fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "voisins")


def fig_symetries():
    """Les symétries (R941) : 1,00 à la classe, mais par franchissement de seuil. À gauche, la probabilité de la bonne classe de
    chaque coquillage, sans puis avec symétries ; à droite, le même essai dans les cinq modes, aux deux niveaux
    (reports/symetries_brier.csv)."""
    from .figures_explo import boite, toile

    lire = lambda i: pd.read_csv(Path("reports") / "preds" / f"{i}.csv", dtype={"id_ind": str}).set_index("id_ind")
    a, b = lire("R54"), lire("R941")
    d = pd.DataFrame({"vrai": a.vrai, "sans": [a.loc[i, "p_" + a.loc[i, "vrai"]] for i in a.index],
                      "avec": [b.loc[i, "p_" + a.loc[i, "vrai"]] for i in a.index]}).sort_values("sans").reset_index()
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    # 1. un coquillage par ligne
    x0, x1, yh, yb = 150, 900, 112, 528
    X = lambda v: x0 + v * (x1 - x0)
    ax.text(44, 40, "Probabilité donnée à la bonne classe, coquillage par coquillage", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    boite(ax, X(0.0), yh - 16, X(0.5) - X(0.0), yb - yh + 32, fc=teinte(ROSE, 0.09), ec="none", r=8, zorder=0)
    ax.text(X(0.25), yh - 30, "réponse fausse", fontsize=pt(15), color=ROSE, ha="center", va="center")
    ax.text(X(0.75), yh - 30, "réponse juste", fontsize=pt(15), color=SARCELLE, ha="center", va="center")
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        ax.plot([X(v), X(v)], [yh - 16, yb + 16], color=ENCRE2 if v == 0.5 else GRILLE, lw=2 if v == 0.5 else 1, zorder=0.5)
        ax.text(X(v), yb + 32, virgule(v), fontsize=pt(15), color=ENCRE3, ha="center", va="center")
    ax.text(X(0.5), yh - 30, "seuil", fontsize=pt(15), color=ENCRE2, ha="center", va="center", fontweight="bold")
    pas_y = (yb - yh) / (len(d) - 1)
    for k, x in d.iterrows():
        y = yh + k * pas_y
        bascule = (x.sans < 0.5) != (x.avec < 0.5)
        c = COULEUR_CLASSE[x.vrai]
        ax.text(x0 - 22, y, x.id_ind.replace("_", "·"), fontsize=pt(15.5 if bascule else 13), fontweight="bold" if bascule else "normal", ha="right", va="center",
                color=ENCRE if bascule else ENCRE2)
        ax.plot([x0 - 12], [y], "o", ms=5.5, color=c)
        ax.plot([X(x.sans), X(x.avec)], [y, y], color=ENCRE if bascule else BORD, lw=3 if bascule else 2, zorder=2, solid_capstyle="round")
        ax.plot([X(x.sans)], [y], "o", ms=9.5, mfc=FOND, mec=ENCRE2, mew=1.8, zorder=3)
        ax.plot([X(x.avec)], [y], "o", ms=10.5, color=c, mec=FOND, mew=1.6, zorder=4)
        if bascule:
            ax.text(X(max(x.sans, x.avec)) + 16, y, f"{virgule(x.sans)} → {virgule(x.avec)}", fontsize=pt(16), fontweight="bold", va="center", color=ENCRE)
    ax.text(X(0.02), yb - 2 * pas_y, f"moyenne des 27 :\n{virgule(d.sans.mean())} → {virgule(d.avec.mean())}", fontsize=pt(15), color=ENCRE2, va="center", linespacing=1.5)
    yl = H - 16
    ax.plot([44], [yl - 2], "o", ms=9.5, mfc=FOND, mec=ENCRE2, mew=1.8)
    ax.text(60, yl, "sans symétries (R54)", fontsize=pt(14), color=ENCRE2, va="center")
    ax.text(290, yl, "avec symétries (R941) :", fontsize=pt(14), color=ENCRE2, va="center")
    for k, (nom, cl) in enumerate((("bivalve", "Bivalve"), ("gastéropode", "Gasteropode"))):
        ax.plot([500 + k * 120], [yl - 2], "o", ms=10.5, color=COULEUR_CLASSE[cl], mec=FOND, mew=1.6)
        ax.text(516 + k * 120, yl, nom, fontsize=pt(14), color=ENCRE2, va="center")
    # 2. le même essai, dix fois
    g = pd.read_csv(Path("reports") / "symetries_brier.csv")
    u0, u1 = 1180, 1600
    ech = 0.10
    U = lambda v: (u0 + u1) / 2 + v / ech * (u1 - u0) / 2
    ax.text(1000, 40, "Le même essai, dix fois : effet général ?", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    ax.text(1000, 72, "Écart de score de Brier, avec − sans symétries (IC 95 %)", fontsize=pt(15), color=ENCRE2, va="center")
    noms = {"200x200": "×200", "200x500": "×500", "200x1500": "×1500", "tous": "les trois", "concat": "concaténés"}
    y = 138
    for niveau in ("classe", "ordre"):
        ax.text(1000, y - 26, niveau.capitalize(), fontsize=pt(16), fontweight="bold", color=ENCRE, va="center")
        for x in g[g.niveau == niveau].itertuples():
            fav = x.difference < 0
            c = SARCELLE if fav else ROSE
            ax.text(u0 - 24, y, noms[x.mode], fontsize=pt(14.5), color=ENCRE2, ha="right", va="center")
            ax.plot([U(max(x.ic_bas, -ech)), U(min(x.ic_haut, ech))], [y, y], color=teinte(c, 0.55), lw=3, solid_capstyle="round", zorder=2)
            ax.plot([U(x.difference)], [y], "o", ms=10, color=c, mec=FOND, mew=1.6, zorder=3)
            y += 34
        y += 44
    yb2 = y - 62
    ax.plot([U(0), U(0)], [104, yb2], color=ENCRE2, lw=2, zorder=1)
    for v in (-0.08, -0.04, 0.04, 0.08):
        ax.plot([U(v), U(v)], [104, yb2], color=GRILLE, lw=1, zorder=0.5)
    for v in (-0.08, 0, 0.08):
        ax.text(U(v), yb2 + 20, virgule(v).replace("-", "−") if v else "0", fontsize=pt(14), color=ENCRE3, ha="center", va="center")
    ax.text(U(-0.045), yb2 + 46, "← mieux avec", fontsize=pt(14), color=SARCELLE, ha="center", va="center")
    ax.text(U(0.045), yb2 + 46, "moins bien avec →", fontsize=pt(14), color=ROSE, ha="center", va="center")
    n_fav = int((g.difference < 0).sum())
    ax.text(1000, H - 16, f"{n_fav} écarts favorables sur {len(g)}, aucun net : la règle écrite avant en demandait 8, dont un net.", fontsize=pt(14.5), color=ENCRE, va="center")
    return enregistrer(fig, "symetries")


def liens_grossissements() -> pd.DataFrame:
    """Ressemblance de chaque paire de coquillages étiquetés à chaque grossissement, avec ce qui relie les deux coquillages."""
    s = pd.read_csv(Path("reports") / "explo" / "similarite_grossissements.csv", dtype={"a": str, "b": str})
    c = pd.read_csv(Path("reports") / "explo" / "coquillages.csv", dtype={"id_ind": str})
    c = c[c.jeu == "etudiants"].set_index("id_ind")
    g = lambda col, x: c[col].reindex(x).to_numpy()
    ml, mo, mc = g("lot", s.a) == g("lot", s.b), g("ordre", s.a) == g("ordre", s.b), g("classe", s.a) == g("classe", s.b)
    s["lien"] = np.select([ml & mo, ml & ~mo, mo, mc], ["même lot, même ordre", "même lot, autre ordre", "même ordre, autre lot", "même classe, autre ordre"], "autre classe")
    return s


def fig_variance():
    """D'où vient la variance de la description d'une tuile (reports/explo/variance.csv, `python -m nacre.eval.variance`) :
    parts par étage, étages au-dessus du hasard, et ressemblance entre coquillages selon ce qui les relie, par grossissement."""
    from .figures_explo import boite, toile

    v = pd.read_csv(Path("reports") / "explo" / "variance.csv").set_index("grossissement")
    G = [("200x200", "×200"), ("200x500", "×500"), ("200x1500", "×1500")]
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    VIOLET, GRIS1, GRIS2 = "#6B4FD8", "#BFB9AC", "#DDD8CC"
    # 1. barres empilées
    ax.text(40, 40, "Ce qui fait varier la description d'une tuile", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    x0, x1 = 112, 530
    segs = [("taxonomie", ["classe", "ordre"], SARCELLE), ("lot, coquillage", ["lot", "coquillage"], VIOLET), ("image", ["image"], GRIS1), ("tuile", ["tuile"], GRIS2)]
    for k, (g, nom) in enumerate(G):
        y = 128 + k * 112
        ax.text(x0 - 18, y + 24, nom, fontsize=pt(18), fontweight="bold", ha="right", va="center", color=ENCRE)
        x = x0
        for j, (lab, cols, coul) in enumerate(segs):
            part = float(v.loc[g, cols].sum())
            w = part * (x1 - x0)
            boite(ax, x + 1, y, max(w - 2, 2), 48, fc=coul, ec="none", r=4, zorder=2)
            t = f"{round(part * 100):d} %"
            if j >= 2:
                ax.text(x + w / 2, y + 24, t, fontsize=pt(16), ha="center", va="center", color=ENCRE, zorder=3)
            elif j == 0:
                ax.text(x + w / 2, y - 14, t, fontsize=pt(15.5), fontweight="bold", ha="center", va="center", color=SARCELLE)
            else:
                ax.text(x + w / 2 + 6, y + 64, t, fontsize=pt(15.5), fontweight="bold", ha="center", va="center", color=VIOLET)
            x += w
    yl = 478
    for j, (lab, _, coul) in enumerate(segs):
        xl = [40, 196, 392, 480][j]
        boite(ax, xl, yl - 9, 18, 18, fc=coul, ec="none", r=4)
        ax.text(xl + 26, yl + 1, {"taxonomie": "classe et ordre", "lot, coquillage": "lot et coquillage"}.get(lab, lab), fontsize=pt(14.5), color=ENCRE2, va="center")
    ax.text(40, 528, "La taxonomie : moins d'un dixième de ce qui distingue deux tuiles.", fontsize=pt(15), color=ENCRE, va="center")
    ax.text(40, 556, "Plus de huit dixièmes se jouent à l'intérieur d'un même coquillage.", fontsize=pt(15), color=ENCRE, va="center")
    ax.text(40, H - 16, "Part de la somme des carrés, étages emboîtés · 5 232 tuiles par grossissement", fontsize=pt(13), color=ENCRE3, va="center")
    # 2. au-dessus du hasard ?
    ax.text(600, 40, "Au-dessus du hasard ?", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    u0, u1, vmax = 722, 980, 0.08
    U = lambda p_: u0 + p_ / vmax * (u1 - u0)
    y = 116
    for etage in ("classe", "ordre", "lot"):
        ax.text(600, y, etage.capitalize(), fontsize=pt(16), fontweight="bold", color=ENCRE, va="center")
        y += 32
        for g, nom in G:
            obs, haut, moy = v.loc[g, etage], v.loc[g, f"{etage}_hasard_haut"], v.loc[g, f"{etage}_hasard"]
            net = obs > haut
            ax.text(u0 - 16, y, nom, fontsize=pt(14.5), color=ENCRE2, ha="right", va="center")
            boite(ax, U(0), y - 9, U(haut) - U(0), 18, fc=GRIS2, ec="none", r=4, zorder=1)
            ax.plot([U(moy), U(moy)], [y - 9, y + 9], color=FOND, lw=2, zorder=2)
            ax.plot([U(obs)], [y], "o", ms=11, color=SARCELLE if net else FOND, mec=FOND if net else ENCRE2, mew=1.8, zorder=3)
            ax.text(U(max(obs, haut)) + 14, y, virgule(obs * 100, 1) + " %", fontsize=pt(14.5), fontweight="bold" if net else "normal", color=ENCRE if net else ENCRE2, va="center")
            y += 34
        y += 14
    yb = y - 30
    for p_ in (0, 0.04, 0.08):
        ax.plot([U(p_), U(p_)], [100, yb], color=GRILLE, lw=1, zorder=0.5)
        ax.text(U(p_), yb + 18, f"{round(p_ * 100)} %", fontsize=pt(13.5), color=ENCRE3, ha="center", va="center")
    boite(ax, 600, H - 25, 30, 16, fc=GRIS2, ec="none", r=4)
    ax.text(638, H - 16, "hasard (97,5 %)", fontsize=pt(13.5), color=ENCRE2, va="center")
    ax.plot([792], [H - 18], "o", ms=11, color=SARCELLE, mec=FOND, mew=1.8)
    ax.text(808, H - 16, "le dépasse", fontsize=pt(13.5), color=ENCRE2, va="center")
    ax.plot([912], [H - 18], "o", ms=10, color=FOND, mec=ENCRE2, mew=1.8)
    ax.text(928, H - 16, "non", fontsize=pt(13.5), color=ENCRE2, va="center")
    # 3. ressemblance selon le lien
    s = liens_grossissements()
    m = s.groupby("lien")[["s200", "s500", "s1500"]].mean()
    n = s.groupby("lien").size()
    ax.text(1060, 40, "Deux coquillages se ressemblent-ils ?", fontsize=pt(20), fontweight="bold", va="center", color=ENCRE)
    ax.text(1060, 72, "Ressemblance moyenne, selon ce qui les relie", fontsize=pt(15), color=ENCRE2, va="center")
    xs = [1310, 1450, 1590]
    yh, yb, lo, hi = 130, 520, -0.25, 0.45
    Y = lambda val: yb - (val - lo) / (hi - lo) * (yb - yh)
    for xx, (_, nom) in zip(xs, G):
        ax.plot([xx, xx], [yh - 8, yb + 8], color=GRILLE, lw=1, zorder=0.5)
        ax.text(xx, yb + 28, nom, fontsize=pt(16), fontweight="bold", color=ENCRE, ha="center", va="center")
    ax.plot([xs[0] - 20, xs[-1] + 20], [Y(0), Y(0)], color=BORD, lw=1.5, zorder=0.6)
    styles = {"même lot, même ordre": (ENCRE, 2.5, 0), "même ordre, autre lot": (SARCELLE, 3.5, -12), "même lot, autre ordre": (ROSE, 3.5, 0),
              "même classe, autre ordre": (ENCRE3, 2, 0), "autre classe": (GRIS1, 2, 0)}
    for lien, (coul, lw, dy) in styles.items():
        vals = m.loc[lien].to_numpy()
        ax.plot(xs, [Y(t) for t in vals], color=coul, lw=lw, zorder=3, solid_capstyle="round")
        ax.plot(xs, [Y(t) for t in vals], "o", ms=9, color=coul, mec=FOND, mew=1.6, zorder=4)
        gras = lw > 3
        ax.text(xs[0] - 20, Y(vals[0]) + dy + (10 if lien == "même lot, même ordre" else 0), f"{lien} ({n[lien]})" + (f" : {virgule(vals[0])}" if gras else ""),
                fontsize=pt(14.5 if gras else 13.5), fontweight="bold" if gras else "normal", color=coul if gras else ENCRE2, ha="right", va="center")
        if gras:
            ax.text(xs[1], Y(vals[1]) + 22, virgule(vals[1]), fontsize=pt(14.5), fontweight="bold", color=coul, ha="center", va="center")
            ax.text(xs[2] + 16, Y(vals[2]) + (6 if lien == "même lot, autre ordre" else 0), virgule(vals[2]), fontsize=pt(14.5), fontweight="bold", color=coul, ha="left", va="center")
    ax.text(1060, H - 16, "Entre parenthèses : nombre de paires. Même lot, autre ordre : le lot 20 seulement.", fontsize=pt(13), color=ENCRE3, va="center")
    return enregistrer(fig, "variance")


def votes_par_coquillage(niveau: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Votes image par image de la référence (reports/explo/votes_images.csv) pour les coquillages évalués par lot, et leur
    résumé par coquillage : part d'images justes, réponse du coquillage juste ou non. Explication, pas un score."""
    v = pd.read_csv(Path("reports") / "explo" / "votes_images.csv", dtype={"id_ind": str})
    r = pd.read_csv(Path("reports") / "preds" / f"{ID_REF[niveau]}.csv", dtype={"id_ind": str}).set_index("id_ind")
    v = v[(v.niveau == niveau) & v.id_ind.isin(r.index[r.evalue])].copy()
    v["juste"] = v.designe == v.vrai
    t = v.groupby("id_ind").agg(part=("juste", "mean"), n=("juste", "size"), vrai=("vrai", "first"))
    t["ok"] = (r.predit == r.vrai).reindex(t.index)
    return v, t.sort_values(["part", "ok"])


def fig_votes():
    """Une case par image : la probabilité que le modèle de référence, appris sans le lot de l'image, donne au bon taxon.
    Un coquillage par ligne, trois blocs par grossissement, images rangées de la plus fausse à la plus juste."""
    from matplotlib.colors import LinearSegmentedColormap

    from .figures_explo import toile

    carte = LinearSegmentedColormap.from_list("votes", [ROSE, "#E3DED3", SARCELLE])
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    G = [("200x200", "×200"), ("200x500", "×500"), ("200x1500", "×1500")]
    pas_x, larg, haut, pas_y, places = 5.5, 4.3, 12, 17.2, 36
    resume = {}
    for k, (niveau, nom) in enumerate((("classe", "Classe"), ("ordre", "Ordre"))):
        v, t = votes_par_coquillage(niveau)
        resume[niveau] = t
        xg = 44 + k * 820
        x0 = xg + 62
        ax.text(xg, 40, nom, fontsize=pt(24), fontweight="bold", va="center", color=ENCRE)
        ax.text(xg + 110, 43, f"{len(t)} coquillages, {len(v)} images", fontsize=pt(15), va="center", color=ENCRE2)
        for j, (_, gnom) in enumerate(G):
            ax.text(x0 + j * (places * pas_x + 14), 84, gnom, fontsize=pt(15), fontweight="bold", color=ENCRE2, va="center")
        xv = x0 + 3 * (places * pas_x + 14) + 4
        ax.text(xv, 84, "images justes", fontsize=pt(13.5), color=ENCRE3, va="center")
        for i, (ident, x) in enumerate(t.iterrows()):
            y = 104 + i * pas_y
            faux = not x.ok
            ax.text(x0 - 12, y + haut / 2, ident.replace("_", "·"), fontsize=pt(15 if faux else 13), fontweight="bold" if faux else "normal", ha="right", va="center",
                    color=ENCRE if faux else ENCRE2)
            for j, (g, _) in enumerate(G):
                pv = np.sort(v[(v.id_ind == ident) & (v.grossissement == g)].p_vrai.to_numpy())
                xb = x0 + j * (places * pas_x + 14)
                for q, val in enumerate(pv):
                    ax.add_patch(plt.Rectangle((xb + q * pas_x, y), larg, haut, color=carte(val), lw=0, zorder=2))
            ax.text(xv + 4, y + haut / 2, f"{round(x.part * 100):d} %", fontsize=pt(15 if faux else 13), fontweight="bold" if faux else "normal", va="center",
                    color=ROSE if faux else ENCRE2)
    # lecture, sous le panneau « ordre »
    c, o = resume["classe"], resume["ordre"]
    fc, fo = c[~c.ok], o[~o.ok]
    pc = " et ".join(f"{round(p_ * 100):d} %" for p_ in fc.part)
    po = ", ".join(f"{round(p_ * 100):d} %" for p_ in fo.part)
    bas = o[o.ok].iloc[0]
    xt, yt = 44 + 820, 104 + len(o) * pas_y + 34
    ax.text(xt, yt, "Deux sortes d'erreurs.", fontsize=pt(19), fontweight="bold", va="center", color=ENCRE)
    ax.text(xt, yt + 32, f"À la classe, des pile-ou-face : {pc} d'images justes.", fontsize=pt(16), va="center", color=ENCRE)
    ax.text(xt, yt + 58, f"À l'ordre, des erreurs franches : {po} d'images justes.", fontsize=pt(16), va="center", color=ENCRE)
    ax.text(xt, yt + 88, f"Un coquillage lu juste peut tenir à peu : {round(bas.part * 100):d} % d'images justes pour {bas.name.replace('_', '·')}.", fontsize=pt(15), va="center", color=ENCRE2)
    # échelle de couleur
    xe, ye = xt, H - 44
    for q in range(60):
        ax.add_patch(plt.Rectangle((xe + q * 4, ye), 4.2, 12, color=carte(q / 59), lw=0))
    ax.text(xe, ye + 26, "0", fontsize=pt(13), color=ENCRE3, va="center", ha="center")
    ax.text(xe + 120, ye + 26, "0,5", fontsize=pt(13), color=ENCRE3, va="center", ha="center")
    ax.text(xe + 240, ye + 26, "1", fontsize=pt(13), color=ENCRE3, va="center", ha="center")
    ax.text(xe + 262, ye + 7, "probabilité donnée au bon taxon par une image", fontsize=pt(14), color=ENCRE2, va="center")
    ax.text(44, H - 14, "Une case : une image, lue par le modèle appris sans son lot. En gras : coquillage lu faux. Explication, pas un score.", fontsize=pt(13.5), color=ENCRE3, va="center")
    return enregistrer(fig, "votes")


def fig_acquisition():
    """Combien de coquillages pour que le critère puisse trancher ? (reports/puissance_acquisition.csv,
    `python -m nacre.eval.puissance agrandir`). Jeux simulés 1 à 8 fois plus grands, tirés parmi les coquillages évalués
    de la référence ; une option qui corrige toutes ses erreurs, ou la moitié ; part des tirages où l'écart est net."""
    from .figures_explo import toile

    d = pd.read_csv(Path("reports") / "puissance_acquisition.csv")
    L, H = 1664, 560
    plt, fig, ax = toile(L, H)
    filet(fig)
    for k, niveau in enumerate(("classe", "ordre")):
        g = d[d.niveau == niveau]
        n0 = int(g.n.min())
        xg, xd, yh, yb = 170 + k * 790, 170 + k * 790 + 560, 120, 420
        X = lambda f: xg + (f - 1) * (xd - xg) / 7
        Y = lambda v: yb - v * (yb - yh)
        ax.text(xg - 80, 46, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(xg + 60 + (20 if niveau == "classe" else 0), 47, f"aujourd'hui : {n0} coquillages notés", fontsize=pt(15.5), color=ENCRE2, va="center")
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            ax.plot([xg - 14, xd + 14], [Y(v), Y(v)], color=GRILLE, lw=1, zorder=0.5)
            ax.text(xg - 24, Y(v), f"{round(100 * v)} %", fontsize=pt(14), color=ENCRE3, ha="right", va="center")
        ax.plot([xg - 14, xd + 14], [Y(0.95), Y(0.95)], color=ENCRE2, lw=1.3, ls=(0, (5, 4)), zorder=0.6)
        ax.text(xd + 20, Y(0.95), "95 %", fontsize=pt(13.5), color=ENCRE2, va="center")
        for part, coul, nom in ((1.0, SARCELLE, "corrige toutes les erreurs"), (0.5, VIOLET, "en corrige la moitié")):
            s = g[g.part_corrigee == part].sort_values("facteur")
            ax.plot([X(f) for f in s.facteur], [Y(v) for v in s.part_nette], color=coul, lw=3, zorder=2, solid_capstyle="round")
            for f, v in zip(s.facteur, s.part_nette):
                ax.plot([X(f)], [Y(v)], "o", ms=12, color=coul, mec=FOND, mew=2, zorder=3)
            seuil = s[s.part_nette >= 0.95]
            if len(seuil):
                f, v = seuil.facteur.iloc[0], seuil.part_nette.iloc[0]
                ax.plot([X(f)], [Y(v)], "o", ms=20, mfc="none", mec=coul, mew=2, zorder=3)
            # étiquette directe, posée sur le point ×3 (les deux courbes y sont bien séparées)
            v3 = float(s[s.facteur == 3].part_nette.iloc[0])
            if part == 1.0:
                ax.text(X(3) - 16, Y(v3) - 24, nom, fontsize=pt(14.5), color=ENCRE, ha="right", va="center", fontweight="bold")
            else:
                ax.text(X(3) + 22, Y(v3) + 26, nom, fontsize=pt(14.5), color=ENCRE, ha="left", va="center", fontweight="bold")
        for f in sorted(g.facteur.unique()):
            ax.text(X(f), yb + 30, f"×{int(f)}", fontsize=pt(15.5), color=ENCRE, ha="center", va="center")
            ax.text(X(f), yb + 56, str(int(n0 * f)), fontsize=pt(13.5), color=ENCRE3, ha="center", va="center")
        ax.text(xg - 34, yb + 30, "jeu", fontsize=pt(13), color=ENCRE3, ha="right", va="center")
        ax.text(xg - 34, yb + 56, "coquillages", fontsize=pt(13), color=ENCRE3, ha="right", va="center")
        ax.text(xg - 110, (yh + yb) / 2, "tirages où l'écart est net", fontsize=pt(13.5), color=ENCRE3, va="center", ha="center", rotation=90)
    ax.text(44, H - 44, "Simulation : jeux tirés avec remise parmi les coquillages évalués de la référence, 60 tirages par point ; même critère que partout (écart apparié, intervalle à 95 % excluant 0).",
            fontsize=pt(14), color=ENCRE3, va="center")
    ax.text(44, H - 18, "Hypothèses favorables : coquillages indépendants (ils arrivent par lots) et option qui ne casse rien. Ordre de grandeur : trois à quatre fois plus de coquillages, au moins.",
            fontsize=pt(14.5), color=ENCRE, va="center", fontweight="bold")
    return enregistrer(fig, "acquisition")


def fig_images():
    """Combien d'images pour que la réponse d'un coquillage ne change plus ? (reports/explo/images_necessaires.csv,
    `python -m nacre.eval.images_necessaires`). Une ligne par coquillage noté, du plus hésitant au plus net ; une case par
    nombre d'images tirées : part des tirages qui redonnent la réponse obtenue avec toutes les images. À droite, la marge
    de la réponse complète (écart entre les deux premières probabilités). Stabilité de la réponse, pas un score."""
    from matplotlib.colors import LinearSegmentedColormap

    from .figures_explo import toile

    d = pd.read_csv(Path("reports") / "explo" / "images_necessaires.csv", dtype={"id_ind": str})
    d = d[d.evalue]
    carte = LinearSegmentedColormap.from_list("stab", ["#EFEAE0", teinte(SARCELLE, 0.45), SARCELLE])
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    tailles = sorted(d.n.unique())
    pas_x, haut = 72, 17
    for k, niveau in enumerate(("classe", "ordre")):
        g = d[d.niveau == niveau]
        ordre = g.groupby("id_ind").marge.first().sort_values().index.tolist()
        x0, yh = 150 + k * 810, 104
        xc = x0 + 78
        xm = xc + len(tailles) * pas_x + 26
        ax.text(x0 - 106, 44, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(x0 + 30 + (20 if niveau == "classe" else 0), 45, f"{len(ordre)} coquillages notés, du plus hésitant au plus net", fontsize=pt(15.5), color=ENCRE2, va="center")
        ax.text(xc - 12, yh - 22, "images tirées", fontsize=pt(13), color=ENCRE3, ha="right", va="center")
        for j, n in enumerate(tailles):
            ax.text(xc + j * pas_x + pas_x / 2 - 1, yh - 22, str(int(n)), fontsize=pt(15), color=ENCRE, ha="center", va="center", fontweight="bold")
        ax.text(xm, yh - 22, "marge", fontsize=pt(13), color=ENCRE3, va="center")
        for i, ident in enumerate(ordre):
            r = g[g.id_ind == ident]
            y = yh + i * haut
            faux = not bool(r.juste.iloc[0])
            ax.text(xc - 12, y + haut / 2 - 1, ident + (" · lu faux" if faux else ""), fontsize=pt(12.5), color=ROSE if faux else ENCRE,
                    ha="right", va="center", fontweight="bold" if faux else "normal")
            for j, n in enumerate(tailles):
                s = r[r.n == n]
                if not len(s):
                    ax.add_patch(plt.Rectangle((xc + j * pas_x, y), pas_x - 2, haut - 2, facecolor="none", edgecolor=GRILLE, lw=0.8, zorder=2))
                    continue
                v = float(s.stabilite.iloc[0])
                ax.add_patch(plt.Rectangle((xc + j * pas_x, y), pas_x - 2, haut - 2, color=carte(np.clip((v - 0.4) / 0.6, 0, 1)), lw=0, zorder=2))
                ax.text(xc + j * pas_x + pas_x / 2 - 1, y + haut / 2 - 1.5, f"{round(100 * v)}", fontsize=pt(11.5), color=FOND if v >= 0.8 else ENCRE,
                        ha="center", va="center", zorder=3, fontweight="bold" if v >= 0.95 else "normal")
            m = float(r.marge.iloc[0])
            ax.plot([xm, xm + 110], [y + haut / 2 - 1] * 2, color=GRILLE, lw=1, zorder=1)
            ax.plot([xm, xm + 110 * m], [y + haut / 2 - 1] * 2, color=ENCRE2, lw=5, solid_capstyle="butt", zorder=2)
            ax.text(xm + 118, y + haut / 2 - 1, virgule(m), fontsize=pt(11.5), color=ENCRE3, va="center")
        yb = yh + len(ordre) * haut + 14
        ax.text(xc - 12, yb, "stables à 95 %", fontsize=pt(13), color=ENCRE, ha="right", va="center", fontweight="bold")
        for j, n in enumerate(tailles):
            s = g[g.n == n]
            ax.text(xc + j * pas_x + pas_x / 2 - 1, yb, f"{int((s.stabilite >= 0.95).sum())} / {len(s)}", fontsize=pt(13.5), color=ENCRE, ha="center", va="center", fontweight="bold")
        if niveau == "ordre":
            yt = yb + 56
            for q, (txt, gras) in enumerate((("Neuf images : trois coquillages sur quatre gardent leur réponse.", True),
                                             ("Une seule image : un sur cinq à la classe, un sur dix à l'ordre.", False),
                                             ("Les plus hésitants (7_2, 4_2, 10_1, 11_4) ne se stabilisent pas, même à quinze :", False),
                                             ("leur marge le disait d'avance (corrélation de rang 0,9 entre marge et stabilité).", False))):
                ax.text(x0 - 60, yt + q * 27, txt, fontsize=pt(15 if gras else 14), color=ENCRE if gras else ENCRE2, va="center", fontweight="bold" if gras else "normal")
    ax.text(44, H - 14, "Une case : part (%) de 500 tirages de n images qui redonnent la réponse obtenue avec toutes les images du coquillage (modèle appris sans son lot, rien n'est réappris). Case vide : moins d'images que n. Stabilité, pas un score.",
            fontsize=pt(12.5), color=ENCRE3, va="center")
    return enregistrer(fig, "images")


def fig_images_jury():
    """Les cinq coquillages du jury, image par image, puis la stabilité de leur réponse au tirage des images
    (reports/explo/votes_probas_jury_<niveau>.csv, images_necessaires_jury.csv). Aucune étiquette du jury n'est lue :
    la couleur d'une case est la probabilité que l'image donne à la réponse du coquillage entier."""
    from matplotlib.colors import LinearSegmentedColormap

    from .figures_explo import toile

    st = pd.read_csv(Path("reports") / "explo" / "images_necessaires_jury.csv", dtype={"id_ind": str})
    carte = LinearSegmentedColormap.from_list("votes", [ROSE, "#E3DED3", SARCELLE])
    stab = LinearSegmentedColormap.from_list("stab", ["#EFEAE0", teinte(SARCELLE, 0.45), SARCELLE])
    ids = ["6_1", "14_1", "16_1", "20_3", "20_6"]
    gross = ["200x200", "200x500", "200x1500"]
    tailles = [1, 2, 3, 5, 9]
    L, H = 1664, 596
    plt, fig, ax = toile(L, H)
    filet(fig)
    haut, pas, larg_g = 30, 8.6, 290
    xi, xs = 400, 400 + 3 * larg_g + 40
    for k, niveau in enumerate(("classe", "ordre")):
        v = pd.read_csv(Path("reports") / "explo" / f"votes_probas_jury_{niveau}.csv", dtype={"id_ind": str})
        cols = [c for c in v.columns if c.startswith("p_")]
        y0 = 96 + k * 236
        ax.text(44, y0 - 44, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        for j, g in enumerate(gross):
            ax.text(xi + j * larg_g, y0 - 18, "×" + g.split("x")[-1], fontsize=pt(14), color=ENCRE2, va="center", fontweight="bold")
        if k == 0:
            ax.text(xi + 70, y0 - 44, "une case : une image, colorée par la probabilité qu'elle donne à la réponse du coquillage", fontsize=pt(14), color=ENCRE3, va="center")
            ax.text(xs, y0 - 44, "réponse retrouvée avec n images (%)", fontsize=pt(14), color=ENCRE3, va="center")
        for j, n in enumerate(tailles):
            ax.text(xs + j * 64 + 31, y0 - 18, str(n), fontsize=pt(15), color=ENCRE, ha="center", va="center", fontweight="bold")
        for i, ident in enumerate(ids):
            g = v[v.id_ind == ident]
            moy = g[cols].mean()
            rep = moy.idxmax()
            y = y0 + i * (haut + 5)
            nom = rep[2:].replace("Gasteropode", "Gastéropode")
            ax.text(44, y + haut / 2, ident, fontsize=pt(15), color=ENCRE, va="center", fontweight="bold")
            ax.text(100, y + haut / 2 + 1, f"{nom} · {virgule(float(moy.max()))}", fontsize=pt(12.5), color=ENCRE2, va="center")
            contre = int((g[cols].idxmax(axis=1) != rep).sum())
            ax.text(xi - 16, y + haut / 2, f"{contre} sur {len(g)} contre" if contre else "aucune contre", fontsize=pt(12), color=ROSE if contre / len(g) >= 0.3 else ENCRE3, va="center", ha="right")
            for j, gr in enumerate(gross):
                p = np.sort(g[g.grossissement == gr][rep].to_numpy())[::-1]
                for q, val in enumerate(p):
                    ax.add_patch(plt.Rectangle((xi + j * larg_g + q * pas, y), pas - 1.4, haut, color=carte(float(val)), lw=0, zorder=2))
            s = st[(st.niveau == niveau) & (st.id_ind == ident)].set_index("n").stabilite
            for j, n in enumerate(tailles):
                val = float(s[n])
                ax.add_patch(plt.Rectangle((xs + j * 64, y), 62, haut, color=stab(np.clip((val - 0.4) / 0.6, 0, 1)), lw=0, zorder=2))
                ax.text(xs + j * 64 + 31, y + haut / 2 - 1, f"{round(100 * val)}", fontsize=pt(14), color=FOND if val >= 0.8 else ENCRE, ha="center", va="center",
                        zorder=3, fontweight="bold" if val >= 0.95 else "normal")
    xe, ye = xi, H - 58
    for q in range(60):
        ax.add_patch(plt.Rectangle((xe + q * 4, ye - 7), 4.2, 14, color=carte(q / 59), lw=0))
    for val, dx in ((0, 0), (0.5, 120), (1, 240)):
        ax.text(xe + dx, ye + 20, virgule(val, 1) if val == 0.5 else str(val), fontsize=pt(12.5), color=ENCRE3, va="center", ha="center")
    ax.text(xe + 262, ye, "probabilité donnée par l'image à la réponse du coquillage", fontsize=pt(13.5), color=ENCRE2, va="center")
    ax.text(xs - 230, ye, "20_6 est le plus partagé : il lui faut 9 de ses 15 images.", fontsize=pt(14.5), color=ENCRE, va="center", fontweight="bold")
    ax.text(44, H - 12, "Modèle de référence appris sur les 27 coquillages étiquetés ; aucune étiquette du jury n'est lue, aucune réponse rendue n'est modifiée. Stable ne veut pas dire juste.", fontsize=pt(12.5), color=ENCRE3, va="center")
    return enregistrer(fig, "images_jury")


def fig_fil():
    """Le fil des essais : chaque essai évalué par lot sur les images d'origine, dans l'ordre où il a été consigné
    (numéro de ligne de RESULTS), score en ordonnée. La référence et son intervalle en fond ; en bas, l'heure de consignation.
    Rien n'est recalculé : scores et heures de memory/RESULTS.md. La figure raconte la démarche, elle ne sert pas à choisir."""
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, L), ax.set_ylim(H, 0), ax.set_axis_off()
    quand = {}
    for l in Path("memory/RESULTS.md").read_text(encoding="utf-8").splitlines():
        if l.startswith("| R"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            quand[c[0]] = c[1]
    r = resultats()
    r["num"] = r.id.str[1:].astype(int)
    r["quand"] = r.id.map(quand)
    nmax = int(r.num.max())
    heures = r.groupby("quand", sort=False).num.min()
    r = r[(r.split == "lot") & ~r.classifieur.str.contains("perturb")].copy()
    r["fam"] = [famille(f, c) for f, c in zip(r.features, r.classifieur)]
    coul = {k: c for k, c, _ in FAMILLES}
    x0, x1, v0, v1 = 300, 1610, 0.30, 1.00
    X = lambda n: x0 + (n - 1) / (nmax - 1) * (x1 - x0)
    hauts = {"classe": 64, "ordre": 318}
    for niveau, nom in (("classe", "Classe"), ("ordre", "Ordre")):
        t = r[r.niveau == niveau].sort_values("num")
        ref = t[t.id == ID_REF[niveau]].iloc[0]
        yh = hauts[niveau]
        yb = yh + 200
        Y = lambda v: yb - (v - v0) / (v1 - v0) * (yb - yh)
        ax.fill_between([x0 - 6, x1 + 6], Y(ref.haut), Y(ref.bas), color=teinte(VIOLET, 0.07), lw=0, zorder=0.6)
        for v in (0.4, 0.6, 0.8, 1.0):
            ax.plot([x0 - 6, x1 + 6], [Y(v), Y(v)], color=GRILLE, lw=0.9, zorder=0.7)
            ax.text(x0 - 14, Y(v), virgule(v, 1), fontsize=pt(12.5), ha="right", va="center", color=ENCRE3)
        ax.plot([x0 - 6, x1 + 6], [Y(ref.bal), Y(ref.bal)], color=VIOLET, lw=1.3, zorder=1)
        for q, n in heures.items():
            ax.plot([X(n), X(n)], [yh - 4, yb + 4], color=BORD, lw=0.9, zorder=0.8)
        apres = t[t.num >= heures["ven 18h"]]  # la référence et le critère ont été fixés vendredi à 18 h (DECISIONS)
        for _, e in t.iterrows():
            if e.id == ref.id:
                continue
            ax.plot([X(e.num)], [Y(e.bal)], "o", ms=4.6, color=coul[e.fam], mec=FOND, mew=0.3, alpha=0.92, zorder=3)
        ax.plot([X(ref.num)], [Y(ref.bal)], "o", ms=10, color=VIOLET, mec=ENCRE, mew=1.2, zorder=5)
        ax.plot([X(ref.num), X(ref.num)], [Y(ref.bal), Y(ref.bas) + 20], color=VIOLET, lw=1.1, zorder=4)
        ax.text(X(ref.num) + 8, Y(ref.bas) + 20, f"référence {ref.id} : {virgule(ref.bal)}", fontsize=pt(13), va="center", color=VIOLET, fontweight="bold", zorder=6)
        au_dessus = int((apres.bal > ref.bal).sum())
        dans = int(round(((apres.bal >= ref.bas) & (apres.bal <= ref.haut)).mean() * 100))
        ax.text(40, yh + 12, nom, fontsize=pt(23), fontweight="bold", va="center", color=ENCRE)
        ax.text(40, yh + 44, f"{len(apres)} essais depuis ven. 18 h", fontsize=pt(14.5), va="center", color=ENCRE2)
        ax.text(40, yh + 88, f"{dans} %", fontsize=pt(26), fontweight="bold", va="center", color=VIOLET)
        ax.text(40, yh + 118, "dans l'intervalle de la référence", fontsize=pt(14), va="center", color=ENCRE2)
        ax.text(40, yh + 150, f"{au_dessus} au-dessus", fontsize=pt(13.5), va="center", color=ENCRE3)
        ax.text(40, yh + 170, "aucun écart apparié net", fontsize=pt(13.5), va="center", color=ENCRE3)
    for niveau in hauts:
        ax.text(X(heures["ven 18h"]) + 5, hauts[niveau] - 12, "référence et critère fixés", fontsize=pt(12.5), va="center", color=VIOLET, fontweight="bold")
    yt = hauts["ordre"] + 200 + 22
    noms = list(heures.index)
    for i, (q, n) in enumerate(heures.items()):
        fin = heures.iloc[i + 1] if i + 1 < len(heures) else nmax
        if X(fin) - X(n) < 44 and i + 1 < len(heures):
            continue
        jour, h = q.split()
        ax.text(X(n) + 4, yt, f"{jour} {h[:-1]} h", fontsize=pt(12.5), va="center", color=ENCRE2)
    ax.text(x0 - 14, yt, "consigné", fontsize=pt(12.5), va="center", ha="right", color=ENCRE3)
    xl = 300
    for k, c, lib in FAMILLES:
        ax.plot([xl], [578], "o", ms=8.5, color=c, mec=FOND, mew=0.5)
        ax.text(xl + 12, 578, lib, fontsize=pt(13.2), va="center", color=ENCRE2)
        xl += 46 + len(lib) * 7.3
    ax.text(40, H - 16, "Un point : un essai par lot sur images d'origine, à sa place dans memory/RESULTS.md. Bande : intervalle à 95 % de la référence (consignée ven. 15 h, désignée à 18 h). "
            "Choisir le meilleur score après coup serait régler sur les lots de test.",
            fontsize=pt(13), va="center", color=ENCRE3)
    return enregistrer(fig, "fil")


def fig_quelles_images():
    """À coquillage égal, quelles images votent le mieux ? (reports/explo/quelles_images.csv et
    quelles_images_grossissements.csv, `python -m nacre.eval.quelles_images`). En haut : corrélation de rang, au sein d'un
    coquillage et d'un grossissement, entre la probabilité du bon taxon et cinq statistiques de l'image ; un point par
    coquillage, médiane et intervalle. En bas : écart de probabilité de chaque grossissement à la moyenne du coquillage."""
    from .figures_explo import toile
    from .quelles_images import resume

    l = pd.read_csv(Path("reports") / "explo" / "quelles_images.csv", dtype={"id_ind": str})
    gr = pd.read_csv(Path("reports") / "explo" / "quelles_images_grossissements.csv", dtype={"id_ind": str})
    noms = {"nettete": "Netteté", "luminosite": "Luminosité", "contraste": "Contraste", "rouge": "Rouge", "bleu": "Bleu"}
    L, H = 1664, 600
    plt, fig, ax = toile(L, H)
    filet(fig)
    rng = np.random.default_rng(0)
    for k, niveau in enumerate(("classe", "ordre")):
        g = l[l.niveau == niveau]
        r = resume(g).set_index("stat")
        xg, xd = 220 + k * 810, 220 + k * 810 + 400
        yh, pas = 124, 40
        X = lambda v: xg + (v + 0.8) / 1.6 * (xd - xg)
        ax.text(xg - 176, 46, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(xg - 20 + (20 if niveau == "classe" else 0), 47, f"{g.id_ind.nunique()} coquillages notés · images comparées au sein d'un même coquillage", fontsize=pt(14.5), color=ENCRE2, va="center")
        ax.text(xg - 176, yh - 36, "Une image vote-t-elle mieux quand elle est plus…", fontsize=pt(13.5), color=ENCRE3, va="center")
        for v in (-0.8, -0.4, 0, 0.4, 0.8):
            ax.plot([X(v), X(v)], [yh - 14, yh + 5 * pas - 14], color=ENCRE2 if v == 0 else GRILLE, lw=1.4 if v == 0 else 1, zorder=0.5)
            ax.text(X(v), yh + 5 * pas, ("+" if v > 0 else "") + virgule(v, 1).replace("-", "−"), fontsize=pt(12.5), color=ENCRE3, ha="center", va="center")
        ax.text(xg - 176, yh + 5 * pas, "corrélation de rang", fontsize=pt(12.5), color=ENCRE3, va="center")
        for i, (s, nom) in enumerate(noms.items()):
            y = yh + i * pas
            x = g[g.stat == s].rho.to_numpy()
            ax.text(xg - 176, y, nom.lower() if s in ("nettete",) else {"luminosite": "claire", "contraste": "contrastée", "rouge": "rouge", "bleu": "bleue"}[s],
                    fontsize=pt(15), color=ENCRE, va="center", fontweight="bold")
            ax.plot(X(x), y + rng.uniform(-7, 7, len(x)), "o", ms=5.5, color=NEUTRE, mec=FOND, mew=0.4, alpha=0.9, zorder=2)
            m = r.loc[s]
            lisible = (m.bas > 0 or m.haut < 0) and m.meme_signe >= 0.75
            coul = SARCELLE if lisible else ENCRE
            ax.plot([X(m.bas), X(m.haut)], [y, y], color=coul, lw=4.5, solid_capstyle="round", zorder=3)
            ax.plot([X(m.mediane)], [y], "o", ms=11, color=coul, mec=FOND, mew=1.8, zorder=4)
            ax.text(xd + 16, y, ("+" if m.mediane > 0 else "−") + virgule(abs(m.mediane)) + (" · lien lisible" if lisible else ""), fontsize=pt(13.5),
                    color=coul, va="center", fontweight="bold" if lisible else "normal")
        # grossissements : écart de probabilité à la moyenne du coquillage
        y2 = yh + 5 * pas + 76
        XG = lambda v: xg + (v + 0.3) / 0.6 * (xd - xg)
        ax.text(xg - 176, y2 - 36, "Un grossissement vote-t-il mieux que les autres ?", fontsize=pt(13.5), color=ENCRE3, va="center")
        t = gr[gr.niveau == niveau]
        for v in (-0.3, -0.15, 0, 0.15, 0.3):
            ax.plot([XG(v), XG(v)], [y2 - 14, y2 + 3 * pas - 14], color=ENCRE2 if v == 0 else GRILLE, lw=1.4 if v == 0 else 1, zorder=0.5)
            ax.text(XG(v), y2 + 3 * pas, ("+" if v > 0 else "") + virgule(v).replace("-", "−"), fontsize=pt(12.5), color=ENCRE3, ha="center", va="center")
        ax.text(xg - 176, y2 + 3 * pas, "écart de probabilité", fontsize=pt(12.5), color=ENCRE3, va="center")
        for i, c in enumerate(("200x200", "200x500", "200x1500")):
            y = y2 + i * pas
            a = t[c].to_numpy()
            b = rng.choice(a, size=(2000, len(a))).mean(axis=1)
            bas, haut = np.percentile(b, 2.5), np.percentile(b, 97.5)
            ax.text(xg - 176, y, "×" + c.split("x")[-1], fontsize=pt(15), color=ENCRE, va="center", fontweight="bold")
            ax.plot(XG(np.clip(a, -0.3, 0.3)), y + rng.uniform(-7, 7, len(a)), "o", ms=5.5, color=NEUTRE, mec=FOND, mew=0.4, alpha=0.9, zorder=2)
            net = bas > 0 or haut < 0
            coul = VIOLET if net else ENCRE
            ax.plot([XG(bas), XG(haut)], [y, y], color=coul, lw=4.5, solid_capstyle="round", zorder=3)
            ax.plot([XG(a.mean())], [y], "o", ms=11, color=coul, mec=FOND, mew=1.8, zorder=4)
            pos = int((a > 0).sum())
            ax.text(xd + 16, y, ("" if abs(a.mean()) < 0.005 else "+" if a.mean() > 0 else "−") + virgule(abs(a.mean())) + f" ({pos} sur {len(a)})", fontsize=pt(13.5), color=coul, va="center")
    ax.text(44, H - 40, "Un point gris : un coquillage. Trait : intervalle à 95 % (bootstrap sur les coquillages) de la médiane (haut) ou de la moyenne (bas) ; entre parenthèses, coquillages au-dessus de zéro. Dix liens regardés, un seul passe notre règle : le hasard y suffit.",
            fontsize=pt(13), color=ENCRE3, va="center")
    ax.text(44, H - 16, "À coquillage égal, ni la netteté ni la lumière ne font mieux voter une image. À la classe, le ×200 vote un peu mieux et le ×1500 un peu moins bien : un indice, pas une règle.",
            fontsize=pt(14.5), color=ENCRE, va="center", fontweight="bold")
    return enregistrer(fig, "quelles_images")


def fig_calibration():
    """Diagramme de fiabilité par coquillage (reports/calibration.csv, calibration_reference.csv,
    `python -m nacre.eval.calibration`). En abscisse la probabilité affichée pour le taxon désigné, en ordonnée la part de
    lectures justes ; sur la diagonale, le modèle est calibré. Points : tous les essais par lot réunis, par tranche, avec
    l'intervalle par bootstrap sur les coquillages. Traits violets : les coquillages de la référence, justes en haut, faux en bas."""
    from .figures_explo import toile

    d = pd.read_csv(Path("reports") / "calibration.csv")
    ref = pd.read_csv(Path("reports") / "calibration_reference.csv", dtype={"id_ind": str})
    L, H = 1664, 600
    plt, fig, ax = toile(L, H)
    filet(fig)
    for k, niveau in enumerate(("classe", "ordre")):
        g = d[d.niveau == niveau]
        r = ref[ref.niveau == niveau]
        xg, xd, yh, yb = 150 + k * 800, 150 + k * 800 + 400, 110, 480
        v0 = 0.3
        X = lambda v: xg + (v - v0) / (1 - v0) * (xd - xg)
        Y = lambda v: yb - (v - v0) / (1 - v0) * (yb - yh)
        ax.text(xg - 90, 46, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(xg + 70 + (20 if niveau == "classe" else 0), 47, f"référence : {len(r)} coquillages · en tout {int(g.lectures.sum())} lectures", fontsize=pt(14.5), color=ENCRE2, va="center")
        for v in (0.4, 0.6, 0.8, 1.0):
            ax.plot([X(v0), X(1)], [Y(v), Y(v)], color=GRILLE, lw=1, zorder=0.5)
            ax.plot([X(v), X(v)], [Y(v0), Y(1)], color=GRILLE, lw=1, zorder=0.5)
            ax.text(X(v0) - 12, Y(v), virgule(v, 1), fontsize=pt(12.5), color=ENCRE3, ha="right", va="center")
            ax.text(X(v), yb + 44, virgule(v, 1), fontsize=pt(12.5), color=ENCRE3, ha="center", va="center")
        ax.plot([X(v0), X(1)], [Y(v0), Y(1)], color=ENCRE2, lw=1.3, ls=(0, (5, 4)), zorder=1)
        ax.text(X(0.46), Y(0.40), "calibré", fontsize=pt(12.5), color=ENCRE2, va="center", rotation=42.5)
        ax.text(X(v0) + 8, Y(0.96), "trop prudent", fontsize=pt(13), color=SARCELLE, va="center", fontweight="bold")
        ax.text(X(1) - 8, Y(0.36), "trop sûr de lui", fontsize=pt(13), color=ROSE, va="center", ha="right", fontweight="bold")
        for _, e in g.iterrows():
            coul = SARCELLE if e.ic_bas > e.proba_moyenne else ROSE if e.ic_haut < e.proba_moyenne else ENCRE
            ax.plot([X(e.proba_moyenne)] * 2, [Y(max(e.ic_bas, v0)), Y(e.ic_haut)], color=coul, lw=4.5, solid_capstyle="round", zorder=3)
            ax.plot([X(e.proba_moyenne)], [Y(e.part_juste)], "o", ms=12, color=coul, mec=FOND, mew=2, zorder=4)
            ax.text(X(e.proba_moyenne) + 12, Y(e.part_juste) + 16, virgule(e.part_juste), fontsize=pt(12.5), color=coul, va="center", fontweight="bold", zorder=5)
        for _, e in r.iterrows():  # les coquillages de la référence : justes au-dessus du cadre, faux au-dessous
            y = yh - 16 if e.juste else yb + 16
            ax.plot([X(e.proba)] * 2, [y - 7, y + 7], color=VIOLET, lw=2, alpha=0.8, zorder=3)
        ax.text(X(v0) - 12, yh - 16, "justes", fontsize=pt(12), color=VIOLET, ha="right", va="center")
        ax.text(X(v0) - 12, yb + 16, "faux", fontsize=pt(12), color=VIOLET, ha="right", va="center")
        ax.text((xg + xd) / 2, yb + 68, "probabilité affichée pour le taxon désigné", fontsize=pt(13.5), color=ENCRE2, ha="center", va="center")
        ax.text(xg - 62, (yh + yb) / 2, "part de lectures justes", fontsize=pt(13.5), color=ENCRE2, ha="center", va="center", rotation=90)
        # lecture, à droite du cadre
        xt = xd + 36
        if niveau == "classe":
            lignes = [("Le modèle est trop prudent.", True), ("Quand il affiche 0,65, il a raison", False), ("87 fois sur 100 ; à 0,75, 96 fois.", False),
                      ("Ses deux erreurs sont sous 0,55.", False)]
        else:
            lignes = [("Rien de tranché.", True), ("Les intervalles sont larges et", False), ("contiennent tous la diagonale.", False),
                      ("Au-dessus de 0,9 : 88 % de justes,", False), ("des erreurs franches y logent.", False)]
        for q, (txt, gras) in enumerate(lignes):
            ax.text(xt, yh + 120 + q * 27, txt, fontsize=pt(15 if gras else 13.5), color=ENCRE if gras else ENCRE2, va="center", fontweight="bold" if gras else "normal")
    ax.text(44, H - 16, "Point : une tranche de probabilité, tous les essais par lot sur images d'origine réunis ; barre : intervalle à 95 %, bootstrap sur les coquillages (les essais ne sont pas indépendants). "
            "Traits violets : la référence. Aucun recalibrage : ce serait régler sur les lots de test.", fontsize=pt(12.5), color=ENCRE3, va="center")
    return enregistrer(fig, "calibration")


def fig_reunion():
    """La règle qui réunit les images d'un coquillage fixe le niveau de confiance (relecture de R54, R56 et R701 à R711,
    reports/preds/). Une ligne par règle, un point par coquillage noté, placé à la probabilité affichée pour le taxon désigné ;
    rose : coquillage lu faux. Le losange donne la confiance moyenne, le trait vertical la part de lectures justes."""
    from .figures_explo import toile

    regles = [("moyenne des probabilités", "référence", {"classe": "R54", "ordre": "R56"}),
              ("vote des images", "", {"classe": "R709", "ordre": "R711"}),
              ("médiane", "", {"classe": "R705", "ordre": "R707"}),
              ("moyenne géométrique", "", {"classe": "R701", "ordre": "R703"})]
    L, H = 1664, 600
    plt, fig, ax = toile(L, H)
    filet(fig)
    v0 = 0.35
    for k, niveau in enumerate(("classe", "ordre")):
        xg, xd = 300 + k * 690, 300 + k * 690 + 470
        X = lambda v: xg + (v - v0) / (1 - v0) * (xd - xg)
        ax.text(xg, 46, niveau.upper(), fontsize=pt(21), fontweight="bold", color=ENCRE, va="center")
        ax.text(xg + 118, 47, "27 coquillages" if niveau == "classe" else "19 coquillages notés", fontsize=pt(14.5), color=ENCRE2, va="center")
        for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            ax.plot([X(v)] * 2, [96, 506], color=GRILLE, lw=1, zorder=0.5)
            ax.text(X(v), 526, virgule(v, 1), fontsize=pt(12.5), color=ENCRE3, ha="center", va="center")
        ax.text((xg + xd) / 2, 552, "probabilité affichée pour le taxon désigné", fontsize=pt(13.5), color=ENCRE2, ha="center", va="center")
        for q, (nom, sous, ids) in enumerate(regles):
            y = 150 + q * 100
            p = pd.read_csv(Path("reports") / "preds" / f"{ids[niveau]}.csv", dtype={"id_ind": str})
            p = p[p.evalue].copy()
            p["juste"] = p.vrai == p.predit
            if k == 0:
                ax.text(xg - 34, y - (9 if sous else 0), nom, fontsize=pt(15), color=ENCRE, ha="right", va="center", fontweight="bold" if sous else "normal")
                if sous:
                    ax.text(xg - 34, y + 16, sous, fontsize=pt(12.5), color=VIOLET, ha="right", va="center")
            ax.plot([X(v0), X(1)], [y, y], color=BORD, lw=1, zorder=0.6)
            # essaim : les points trop proches s'écartent verticalement
            poses = []
            for _, e in p.sort_values(["juste", "proba_max"]).iterrows():  # les coquillages lus faux d'abord, à leur place exacte
                x0 = X(e.proba_max)
                x, dy = x0, 0
                libre = False
                for dx in (0, -10, -20, -30, -40):
                    for cran in (0, -10, 10, -20, 20, -30, 30):
                        if all(abs(x0 + dx - xo) > 9 or abs(cran - yo) > 9 for xo, yo in poses):
                            x, dy, libre = x0 + dx, cran, True
                            break
                    if libre:
                        break
                poses.append((x, dy))
                ax.plot([x], [y + dy], "o", ms=7.5 if e.juste else 10.5, color=SARCELLE if e.juste else ROSE, mec=FOND, mew=1.4,
                        zorder=3 if e.juste else 4)
            conf, juste = p.proba_max.mean(), p.juste.mean()
            ecart = conf - juste
            ax.plot([X(juste)] * 2, [y - 40, y + 40], color=ENCRE, lw=2.2, zorder=2)
            ax.plot([X(conf)], [y - 40], marker="D", ms=9, color=VIOLET, mec=FOND, mew=1.5, zorder=5)
            ax.plot([X(conf), X(juste)], [y - 40, y - 40], color=VIOLET, lw=2, zorder=2, solid_capstyle="round")
            txt = f"confiance {virgule(conf)} · justes {virgule(juste)}"
            ax.text(xd + 14, y - 9, txt, fontsize=pt(12.5), color=ENCRE2, va="center")
            verdict = "prudente" if ecart < -0.05 else "trop sûre" if ecart > 0.05 else "à niveau"
            ax.text(xd + 14, y + 12, verdict, fontsize=pt(12.5), color=SARCELLE if ecart < -0.05 else ROSE if ecart > 0.05 else ENCRE2,
                    va="center", fontweight="bold")
    # légende
    xl, yl = 300, 584
    ax.plot([xl], [yl], "o", ms=8.5, color=SARCELLE, mec=FOND, mew=1.6)
    ax.text(xl + 12, yl, "coquillage lu juste", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.plot([xl + 190], [yl], "o", ms=10.5, color=ROSE, mec=FOND, mew=1.6)
    ax.text(xl + 203, yl, "lu faux", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.plot([xl + 300], [yl], marker="D", ms=9, color=VIOLET, mec=FOND, mew=1.5)
    ax.text(xl + 313, yl, "confiance moyenne", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.plot([xl + 490] * 2, [yl - 9, yl + 9], color=ENCRE, lw=2.2)
    ax.text(xl + 501, yl, "part de lectures justes", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.text(xl + 680, yl, "Mêmes images, même classifieur, par lot ; seule la règle change (R54, R56, R701 à R711). Points écartés pour la lecture.",
            fontsize=pt(12.5), color=ENCRE3, va="center")
    return enregistrer(fig, "reunion")


def fig_approches():
    """Les autres approches de samedi (R964 à R989, et le témoin « tête seule » s'il est consigné) face aux cinq coquillages
    que la référence lit faux. Une ligne par approche, une colonne par coquillage : le point est la probabilité donnée au bon
    taxon quand son lot est tenu à l'écart (reports/preds/) ; à droite, l'exactitude du juge commun (RESULTS)."""
    from .figures_explo import toile

    r = resultats().set_index("id")
    lignes = [("référence", "description gelée + régression", ("R54", "R56", "R53", "R55")),
              ("second ordre", "covariance des motifs, seule", ("R965", "R967", "R964", "R966")),
              ("second ordre + référence", "fusion des deux lectures", ("R973", "R975", "R972", "R974")),
              ("épisodes entre lots", "projection apprise, prototypes", ("R977", "R979", "R976", "R978")),
              ("épisodes, retouche", "une seule retouche annoncée", ("R985", "R987", "R984", "R986")),
              ("réseau entraîné", "deux derniers blocs, par pli", ("R988", "R989", None, None))]
    temoin = r[r.note.str.contains("TÉMOIN du réseau entraîné", regex=False)]
    if len(temoin) >= 2:
        ids = {n: temoin[temoin.niveau == n].index[-1] for n in ("classe", "ordre")}
        lignes.append(("tête seule", "témoin : blocs gelés", (ids["classe"], ids["ordre"], None, None)))
    suivis = [("classe", "10_1"), ("classe", "11_4"), ("ordre", "4_3"), ("ordre", "4_4"), ("ordre", "20_4")]

    def lecture(rid, coq):
        q = pd.read_csv(Path("reports") / "preds" / f"{rid}.csv", dtype={"id_ind": str}).set_index("id_ind").loc[coq]
        return float(q[f"p_{q.vrai}"]), q.vrai == q.predit, q.vrai

    L, H = 1664, 150 + 62 * len(lignes) + 60
    plt, fig, ax = toile(L, H)
    filet(fig)
    x0, larg, pas = 330, 150, 180
    X = lambda k, v: x0 + k * pas + v * larg
    ax.text(x0, 40, "CLASSE", fontsize=pt(17), fontweight="bold", color=ENCRE, va="center")
    ax.text(x0 + 2 * pas, 40, "ORDRE", fontsize=pt(17), fontweight="bold", color=ENCRE, va="center")
    ax.text(x0 + 82, 41, "deux coquillages lus faux", fontsize=pt(13), color=ENCRE2, va="center")
    ax.text(x0 + 2 * pas + 76, 41, "trois coquillages lus faux", fontsize=pt(13), color=ENCRE2, va="center")
    yh, y1 = 150, 150 + 62 * (len(lignes) - 1)
    for k, (niveau, coq) in enumerate(suivis):
        pref, _, vrai = lecture(lignes[0][2][0 if niveau == "classe" else 1], coq)
        ax.text(X(k, 0), 78, coq.replace("_", "·"), fontsize=pt(17), fontweight="bold", color=ENCRE, va="center")
        ax.text(X(k, 0) + 52, 79, vrai.replace("Gasteropode", "Gastéropode"), fontsize=pt(12.5), color=ENCRE2, va="center")
        for v in (0, 0.5, 1):
            ax.plot([X(k, v)] * 2, [yh - 30, y1 + 30], color=GRILLE, lw=1, zorder=0.5)
            ax.text(X(k, v), y1 + 46, virgule(v, 1) if v else "0", fontsize=pt(11.5), color=ENCRE3, ha="center", va="center")
        ax.plot([X(k, pref)] * 2, [yh - 30, y1 + 30], color=ENCRE2, lw=1.4, ls=(0, (3, 3)), zorder=1)
    xn = x0 + 5 * pas + 10
    for j, (a, b) in enumerate((("classe", "par lot"), ("ordre", "par lot"), ("classe", "par coquillage"), ("ordre", "par coquillage"))):
        ax.text(xn + j * 92 + 40, 70, a, fontsize=pt(13.5), fontweight="bold", color=ENCRE, ha="center", va="center")
        ax.text(xn + j * 92 + 40, 90, b, fontsize=pt(11.5), color=ENCRE2, ha="center", va="center")
    ax.text(xn + 2 * 92 - 6, 40, "EXACTITUDE (juge commun)", fontsize=pt(13), fontweight="bold", color=ENCRE, ha="center", va="center")
    for q, (nom, sous, ids) in enumerate(lignes):
        y = yh + 62 * q
        if q % 2 == 0:
            ax.add_patch(plt.Rectangle((40, y - 31), L - 80, 62, color=PERLE, alpha=0.55, lw=0, zorder=0.2))
        ax.text(60, y - 10, nom, fontsize=pt(15.5), color=ENCRE, va="center", fontweight="bold" if q == 0 else "normal")
        ax.text(60, y + 13, sous, fontsize=pt(12), color=ENCRE2, va="center")
        for k, (niveau, coq) in enumerate(suivis):
            pv, juste, _ = lecture(ids[0 if niveau == "classe" else 1], coq)
            ax.plot([X(k, 0), X(k, 1)], [y, y], color=BORD, lw=1, zorder=0.8)
            ax.plot([X(k, pv)], [y], "o", ms=11.5, color=SARCELLE if juste else ROSE, mec=FOND, mew=1.6, zorder=4)
            ax.text(X(k, pv) + (13 if pv < 0.72 else -13), y - 14, virgule(pv), fontsize=pt(12), color=SARCELLE if juste else ENCRE2,
                    ha="left" if pv < 0.72 else "right", va="center", fontweight="bold" if juste else "normal")
        for j, rid in enumerate(ids):
            if rid is None:
                ax.text(xn + j * 92 + 40, y, "·", fontsize=pt(15), color=ENCRE3, ha="center", va="center")
                continue
            v, vref = r.loc[rid].bal, r.loc[lignes[0][2][j]].bal
            ax.text(xn + j * 92 + 40, y, virgule(v), fontsize=pt(15), ha="center", va="center", fontweight="bold" if q == 0 else "normal",
                    color=ENCRE if q == 0 or abs(v - vref) < 0.005 else SARCELLE if v > vref else ROSE)
    yl = H - 22
    ax.plot([60], [yl], "o", ms=10, color=ROSE, mec=FOND, mew=1.5)
    ax.text(73, yl, "encore lu faux", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.plot([200], [yl], "o", ms=10, color=SARCELLE, mec=FOND, mew=1.5)
    ax.text(213, yl, "corrigé", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.plot([290, 290], [yl - 9, yl + 9], color=ENCRE2, lw=1.4, ls=(0, (3, 3)))
    ax.text(301, yl, "référence", fontsize=pt(12.5), color=ENCRE2, va="center")
    ax.text(410, yl, "Point : probabilité donnée au bon taxon, le lot du coquillage tenu à l'écart. Exactitude : sarcelle au-dessus de la référence, "
            "rose en dessous ; aucun écart apparié d'exactitude net en faveur d'une approche.", fontsize=pt(12), color=ENCRE3, va="center")
    return enregistrer(fig, "approches")


FIGS = {"couches": fig_couches, "erreurs": fig_erreurs, "pistes_classifieur": fig_pistes_classifieur,
        "pistes_description": fig_pistes_description, "pistes_microscope": fig_pistes_microscope, "stabilite": fig_stabilite, "flou": fig_flou, "pistes_prise_de_vue": fig_pistes_prise_de_vue, "mise_au_point": fig_mise_au_point, "durci": fig_durci, "exposition": fig_exposition, "seuil": fig_seuil, "dose": fig_dose, "mur": fig_mur, "lot_taxon": fig_lot_taxon, "confusions": fig_confusions, "consignes": fig_consignes, "collier": fig_collier, "voisins": fig_voisins, "netegale": fig_netegale, "avis": fig_avis, "arbres": fig_arbres, "puissance": fig_puissance, "brier": fig_brier, "symetries": fig_symetries, "variance": fig_variance, "votes": fig_votes, "acquisition": fig_acquisition, "images": fig_images, "images_jury": fig_images_jury, "fil": fig_fil, "quelles_images": fig_quelles_images, "calibration": fig_calibration, "reunion": fig_reunion, "approches": fig_approches}


def main(noms: list[str]) -> None:
    for nom in noms or list(FIGS):
        FIGS[nom]()


if __name__ == "__main__":
    main(sys.argv[1:])
