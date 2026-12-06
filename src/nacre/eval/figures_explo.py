"""Figures d'exploration des données, direction artistique « nacre » : fond perle, filet irisé, encres sombres.

    PYTHONPATH=src python -m nacre.eval.figures_explo [nom ...]     (lit reports/explo/*.csv, écrit reports/figures/explo_*.png)

Une idée par figure, taille pensée pour une diapo (1664 px de large, dpi 100, enregistrée en double résolution).
La couleur suit l'ordre taxonomique (palette commune, validée sur le fond perle) ; le texte reste dans les encres.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.common.style import COULEUR_ORDRE

PX = 1 / 100
FOND, CARTE, BORD = "#FBFAF7", "#FFFFFF", "#E5E1D8"
ENCRE, ENCRE2, ENCRE3, GRILLE = "#14202E", "#3F4B5B", "#6B7280", "#ECE8DF"
IRIS = ["#F3C6D3", "#CFC4F2", "#B5DDF0", "#BFE9D6", "#F4E6B0"]  # rose, lavande, glacier, menthe, or pâle
NEUTRE = "#9AA3AF"
NIVEAUX = ["classe", "ordre", "famille", "genre", "espece"]
NOM_NIVEAU = {"classe": "CLASSE", "ordre": "ORDRE", "famille": "FAMILLE", "genre": "GENRE", "espece": "ESPÈCE"}
NOM_CLASSE = {"Gasteropode": "Gastéropode", "Bivalve": "Bivalve"}
GROSS = ["200x200", "200x500", "200x1500"]
NOM_GROSS = {"200x200": "×200", "200x500": "×500", "200x1500": "×1500"}
UM_PAR_PX = {"200x200": 0.74, "200x500": 0.29, "200x1500": 0.10}
EXPLO = Path("reports") / "explo"
FIGURES = Path("reports") / "figures"


def pt(px: float) -> float:
    """Taille de police en points pour une hauteur voulue en pixels de diapo."""
    return px * 72 / 100


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": FOND, "axes.facecolor": FOND, "savefig.facecolor": FOND, "figure.dpi": 100,
        "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": pt(22),
        "text.color": ENCRE, "axes.labelcolor": ENCRE2, "xtick.color": ENCRE3, "ytick.color": ENCRE3,
        "axes.edgecolor": BORD, "axes.linewidth": 1.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 1.2, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2.5, "xtick.major.size": 0, "ytick.major.size": 0,
    })
    return plt


def cmap_iris():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("iris", IRIS)


def filet(fig, y: float = 0.985, h: float = 0.012, x0: float = 0.0, x1: float = 1.0, alpha: float = 1.0):
    """Filet irisé : la signature des planches."""
    ax = fig.add_axes([x0, y, x1 - x0, h], zorder=5)
    ax.imshow(np.linspace(0, 1, 512)[None, :], aspect="auto", cmap=cmap_iris(), alpha=alpha)
    ax.set_axis_off()


def halo(ax, x: float, y: float, w: float, h: float, alpha: float = 0.5, zorder: float = 0.5):
    """Nappe irisée douce derrière une zone (dégradé horizontal, bords fondus)."""
    g = np.linspace(0, 1, 256)[None, :].repeat(64, axis=0)
    rgba = cmap_iris()(g)
    fondu = np.minimum(1, np.minimum(np.linspace(0, 4, 64), np.linspace(4, 0, 64)))[:, None]
    rgba[..., 3] = alpha * fondu
    ax.imshow(rgba, extent=(x, x + w, y + h, y), aspect="auto", zorder=zorder, interpolation="bicubic")


def toile(largeur: int, hauteur: int):
    """Figure dont les coordonnées sont les pixels de la diapo, origine en haut à gauche."""
    plt = _plt()
    fig = plt.figure(figsize=(largeur * PX, hauteur * PX))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, largeur)
    ax.set_ylim(hauteur, 0)
    ax.set_axis_off()
    return plt, fig, ax


def boite(ax, x, y, w, h, fc=CARTE, ec=BORD, lw=1.5, r=8, **kw):
    from matplotlib.patches import FancyBboxPatch

    p = FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.1), max(h - 2 * r, 0.1), boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, **kw)
    ax.add_patch(p)
    return p


def teinte(couleur: str, part: float = 0.2) -> tuple:
    """Couleur mêlée au fond perle (part = proportion de couleur)."""
    from matplotlib.colors import to_rgb

    c, f = np.array(to_rgb(couleur)), np.array(to_rgb(FOND))
    return tuple(part * c + (1 - part) * f)


def couleur(ordre) -> str:
    return COULEUR_ORDRE.get(str(ordre), NEUTRE)


def enregistrer(fig, nom: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    chemin = FIGURES / f"explo_{nom}.png"
    fig.savefig(chemin, dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("écrit", chemin)
    return chemin


def coquillages() -> pd.DataFrame:
    c = pd.read_csv(EXPLO / "coquillages.csv", dtype={"id_ind": str})
    for n in NIVEAUX:
        c[n] = c[n].fillna("?")
    c["individu"] = c["id_ind"].str.split("_").str[1].astype(int)
    return c


# ------------------------------------------------------------------ 1. le jeu en un coup d'œil
def fig_jeu():
    c = coquillages()
    c = c[c.jeu == "etudiants"].copy()
    c["_cl"] = (c["classe"] != "Bivalve").astype(int)
    taille = c.groupby("ordre")["id_ind"].transform("size")
    c = c.assign(_t=-taille).sort_values(["_cl", "_t", "ordre", "famille", "genre", "espece", "lot", "individu"]).reset_index(drop=True)
    n, L, H = len(c), 1664, 624
    plt, fig, ax = toile(L, H)
    filet(fig)
    y0, hl = 70, (H - 70 - 8) / n
    cols = [("classe", 8, 190), ("ordre", 210, 185), ("famille", 407, 210), ("genre", 629, 180), ("espece", 821, 235)]
    x_lot, x_img, w_img = 1072, 1250, 340
    for niv, x, w in cols:
        connus = c.loc[c[niv] != "Inconnu", niv].nunique()
        ax.text(x + 4, 48, f"{NOM_NIVEAU[niv]} · {connus}", fontsize=pt(18), color=ENCRE3, fontweight="bold", va="baseline")
    ax.text(x_lot + 4, 48, f"LOT · {c['lot'].nunique()}", fontsize=pt(18), color=ENCRE3, fontweight="bold", va="baseline")
    ax.text(x_img - 62, 48, f"COQUILLAGE · {n}", fontsize=pt(18), color=ENCRE3, fontweight="bold", va="baseline")
    ax.text(x_img + w_img + 60, 48, "IMAGES MICRO", fontsize=pt(18), color=ENCRE3, fontweight="bold", va="baseline", ha="right")

    for k, (niv, x, w) in enumerate(cols):
        chemin = c[NIVEAUX[: k + 1]].astype(str).agg("/".join, axis=1)
        debut = 0
        for i in range(1, n + 1):
            if i == n or chemin[i] != chemin[debut]:
                val, o = c.loc[debut, niv], c.loc[debut, "ordre"]
                ya, h = y0 + debut * hl + 1.5, (i - debut) * hl - 3
                inconnu = val == "Inconnu"
                if niv == "classe":
                    boite(ax, x, ya, w, h, fc="#F1EEE7", ec="none", r=7)
                    ax.plot([x + 3, x + 3], [ya + 9, ya + h - 9], color=ENCRE, lw=5, solid_capstyle="round")
                elif inconnu:
                    boite(ax, x, ya, w, h, fc=FOND, ec=BORD, lw=1.2, r=7, ls=(0, (3, 3)))
                else:
                    boite(ax, x, ya, w, h, fc=teinte(couleur(o), 0.20 if niv == "ordre" else 0.11), ec="none", r=7)
                    if niv == "ordre":
                        ax.plot([x + 3, x + 3], [ya + 9, ya + h - 9] if h > 20 else [ya + h / 2, ya + h / 2], color=couleur(o), lw=5, solid_capstyle="round")
                nom = NOM_CLASSE.get(val, val)
                if niv == "espece" and not inconnu:
                    nom = nom.split()[-1] if len(nom.split()) > 1 else nom
                etiq = "non renseigné" if inconnu else nom
                gras = "bold" if niv in ("classe", "ordre") else "normal"
                ax.text(x + 16, ya + h / 2, etiq, fontsize=pt(17), va="center", ha="left",
                        color=ENCRE3 if inconnu else ENCRE, fontweight=gras, fontstyle="italic" if (niv in ("genre", "espece") and not inconnu) else "normal")
                if i - debut > 1 and niv in ("classe", "ordre"):
                    ax.text(x + w - 12, ya + h / 2, f"{i - debut}", fontsize=pt(17), va="center", ha="right", color=ENCRE3)
                debut = i
    # lots : une pastille par groupe de lignes voisines du même lot
    debut = 0
    for i in range(1, n + 1):
        if i == n or c.loc[i, "lot"] != c.loc[debut, "lot"]:
            ya, h = y0 + debut * hl + 1.5, (i - debut) * hl - 3
            melange = c.loc[debut, "lot"] == 20
            boite(ax, x_lot, ya, 96, h, fc=CARTE if not melange else "#FDEBDD", ec=BORD if not melange else "#F2B48A", lw=1.2, r=7)
            ax.text(x_lot + 48, ya + h / 2, f"lot {c.loc[debut, 'lot']}", fontsize=pt(16), va="center", ha="center", color=ENCRE2)
            debut = i
    # images par coquillage
    m = c["n_micro"].max()
    for i, r in c.iterrows():
        yc = y0 + i * hl + hl / 2
        lg = w_img * r["n_micro"] / m
        boite(ax, x_img, yc - 5.5, lg, 11, fc=couleur(r["ordre"]), ec="none", r=4)
        ax.text(x_img + lg + 10, yc, f"{int(r['n_micro'])}", fontsize=pt(16), va="center", color=ENCRE2)
        ax.text(x_img - 14, yc, r["id_ind"].replace("_", "·"), fontsize=pt(16), va="center", ha="right", color=ENCRE2)
    return enregistrer(fig, "jeu")


# ------------------------------------------------------------------ 2. lots et ordres : le piège
def fig_lots():
    c = coquillages()
    etu = c[c.jeu == "etudiants"].copy()
    erreurs = {}
    for niv, rid in (("classe", "R54"), ("ordre", "R56")):
        f = Path("reports") / "preds" / f"{rid}.csv"
        if f.exists():
            p = pd.read_csv(f, dtype={"id_ind": str})
            for i in p[p.evalue & (p.vrai != p.predit)]["id_ind"]:
                erreurs.setdefault(i, []).append(niv)
    ordres = (etu.assign(_cl=(etu.classe != "Bivalve").astype(int), _n=-etu.groupby("ordre")["id_ind"].transform("size"))
              .sort_values(["_cl", "_n", "ordre"])[["classe", "ordre"]].drop_duplicates().reset_index(drop=True))
    rang = {o: i for i, o in enumerate(ordres["ordre"])}
    lots = sorted(etu["lot"].unique(), key=lambda l: (l == 20, min(rang[o] for o in etu[etu.lot == l]["ordre"]), l))
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    x0, y0, pas_x, pas_y = 330, 104, 86, 58
    xs = {l: x0 + k * pas_x + (26 if l == 20 else 0) for k, l in enumerate(lots)}
    # colonne du lot 20 mise en avant
    boite(ax, xs[20] - 40, y0 - 78, 80, len(ordres) * pas_y + 92, fc="#FDEBDD", ec="none", r=14, zorder=0.4)
    for l in lots:
        ax.text(xs[l], y0 - 42, f"{l}", fontsize=pt(21), ha="center", va="center", color=ENCRE, fontweight="bold" if l == 20 else "normal")
    ax.text(x0 - 46, y0 - 42, "lot", fontsize=pt(19), ha="right", va="center", color=ENCRE3)
    for k, r in ordres.iterrows():
        y = y0 + k * pas_y + pas_y / 2
        ax.plot([x0 - 36, xs[lots[-1]] + 36], [y, y], color=GRILLE, lw=1.2, zorder=0.6)
        ax.plot([150], [y], "o", ms=11, color=couleur(r["ordre"]), mec="none")
        ax.text(166, y, r["ordre"], fontsize=pt(21), va="center", color=ENCRE)
    for cl, g in ordres.groupby("classe", sort=False):
        ya, yb = y0 + g.index.min() * pas_y + 10, y0 + (g.index.max() + 1) * pas_y - 10
        ax.plot([112, 112], [ya, yb], color=ENCRE, lw=4, solid_capstyle="round")
        ax.text(96, (ya + yb) / 2, NOM_CLASSE[cl], fontsize=pt(20), rotation=90, va="center", ha="center", color=ENCRE, fontweight="bold")
    for (l, o), g in etu.groupby(["lot", "ordre"]):
        y = y0 + rang[o] * pas_y + pas_y / 2
        k = len(g)
        for j, (_, r) in enumerate(g.sort_values("individu").iterrows()):
            n_ligne = min(k - 3 * (j // 3), 3)
            xx = xs[l] + (j % 3 - (n_ligne - 1) / 2) * 23
            yy = y + (j // 3 - (0.5 if k > 3 else 0)) * 23
            faux = erreurs.get(r["id_ind"])
            if faux:
                ax.plot([xx], [yy], "o", ms=14.5, color=FOND, mec=couleur(o), mew=2.6, zorder=3)
                ax.plot([xx], [yy], "x", ms=6.5, color=ENCRE, mew=2.2, zorder=4)
            else:
                ax.plot([xx], [yy], "o", ms=17, color=couleur(o), mec=FOND, mew=2, zorder=3)
    # légende et lecture
    xl, yl = 1478, 150
    ax.plot([xl], [yl], "o", ms=17, color=NEUTRE, mec=FOND, mew=2)
    ax.text(xl + 20, yl, "un coquillage", fontsize=pt(18), va="center", color=ENCRE2)
    ax.plot([xl], [yl + 40], "o", ms=14.5, color=FOND, mec=NEUTRE, mew=2.6)
    ax.plot([xl], [yl + 40], "x", ms=6.5, color=ENCRE, mew=2.2)
    ax.text(xl + 20, yl + 40, "mal classé", fontsize=pt(18), va="center", color=ENCRE2)
    for k, t in enumerate(("à la classe ou à l'ordre,", "quand son lot est tenu", "à l'écart (R54, R56)")):
        ax.text(xl - 10, yl + 74 + 24 * k, t, fontsize=pt(15.5), va="center", color=ENCRE3)
    n_mono = sum(etu[etu.lot == l]["ordre"].nunique() == 1 for l in lots)
    yb = y0 + len(ordres) * pas_y + 44
    ax.text(x0 - 36, yb, f"{n_mono} lots sur {len(lots)} ne contiennent qu'un seul ordre : reconnaître le lot suffirait à « trouver » le taxon.",
            fontsize=pt(21), va="center", color=ENCRE)
    ax.text(x0 - 36, yb + 34, f"Les {len(erreurs)} coquillages mal classés sont ceux dont le lot, une fois retiré, laisse peu ou pas de proches parents.",
            fontsize=pt(21), va="center", color=ENCRE2)
    return enregistrer(fig, "lots")


# ------------------------------------------------------------------ 3. galerie des textures
def fig_galerie():
    from matplotlib import patheffects
    from PIL import Image

    c = coquillages()
    etu = c[c.jeu == "etudiants"]
    choix = ["13_1", "12_1", "4_1", "11_1", "10_1", "20_1", "20_2"]
    T, gap, xg = 166, 9, 118
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    contour = [patheffects.withStroke(linewidth=3, foreground="#14202E")]
    barre = {"200x200": 50, "200x500": 20, "200x1500": 5}
    for j, g in enumerate(GROSS):
        y = 96 + j * (T + gap)
        ax.text(xg - 18, y + T / 2, NOM_GROSS[g], fontsize=pt(26), ha="right", va="center", color=ENCRE, fontweight="bold")
    for i, idc in enumerate(choix):
        r = etu[etu.id_ind == idc].iloc[0]
        x = xg + i * (T + gap)
        ax.plot([x + 9], [38], "o", ms=11, color=couleur(r["ordre"]))
        ax.text(x + 24, 38, r["ordre"], fontsize=pt(20), va="center", color=ENCRE, fontweight="bold")
        ax.text(x + 2, 70, f"{NOM_CLASSE[r['classe']]} · {idc.replace('_', '·')}", fontsize=pt(15.5), va="center", color=ENCRE3)
        for j, g in enumerate(GROSS):
            y = 96 + j * (T + gap)
            f = EXPLO / "tuiles" / f"etudiants_{idc}_{g}.jpg"
            if not f.exists():
                continue
            im = ax.imshow(np.asarray(Image.open(f).convert("RGB")), extent=(x, x + T, y + T, y), zorder=1, interpolation="lanczos")
            im.set_clip_path(boite(ax, x, y, T, T, fc="none", ec="none", r=10))
            lg = barre[g] / UM_PAR_PX[g] * T / 224
            ax.plot([x + 12, x + 12 + lg], [y + T - 14, y + T - 14], color="white", lw=4, solid_capstyle="butt", path_effects=contour, zorder=3)
            ax.text(x + 12, y + T - 24, f"{barre[g]} µm", fontsize=pt(15), color="white", fontweight="bold", va="bottom", path_effects=contour, zorder=3)
    xn = xg + len(choix) * (T + gap) + 34
    ax.text(xn, 120, "Comment lire", fontsize=pt(19), fontweight="bold", va="center")
    for k, t in enumerate(("Chaque vignette est une tuile", "de 224 pixels, telle que le", "réseau la reçoit.", "", "Pour chaque coquillage, c'est", "la tuile la plus typique : la plus",
                           "proche de sa description", "moyenne à ce grossissement.", "", "Un coquillage par ordre.", "La couleur n'est pas corrigée.")):
        ax.text(xn, 160 + k * 29, t, fontsize=pt(16.5), va="center", color=ENCRE2)
    return enregistrer(fig, "galerie")


def placer(ax, etiquettes, points, styles=None):
    """Pose chaque étiquette près de son ancre, à l'endroit le plus dégagé (marques et étiquettes déjà posées)."""
    styles = styles or {"lot": dict(fontsize=pt(14.5), color=ENCRE3), "jury": dict(fontsize=pt(15.5), color=ENCRE, fontweight="bold")}
    tr = ax.transData.transform
    occupe = [(x, y, 11, 11) for x, y in tr(points)]  # centre et demi-tailles en pixels
    limites = ax.get_window_extent()
    candidats = [(dx, dy) for r in (22, 30, 40, 54) for dx, dy in ((0, -r), (0, r), (r * 1.6, 0), (-r * 1.6, 0), (r * 1.3, -r * 0.7), (-r * 1.3, -r * 0.7), (r * 1.3, r * 0.7), (-r * 1.3, r * 0.7))]
    for x, y, texte, style in sorted(etiquettes, key=lambda e: e[3] != "jury"):
        px, py = tr((x, y))
        demi = (len(texte) * (5.2 if style == "jury" else 4.3), 9)
        meilleur, score = candidats[0], -1e9
        for dx, dy in candidats:
            cx, cy = px + dx, py + dy
            if not (limites.x0 + demi[0] < cx < limites.x1 - demi[0] and limites.y0 + demi[1] < cy < limites.y1 - demi[1]):
                continue
            recouvre = sum(max(0, min(cx + demi[0], ox + ow) - max(cx - demi[0], ox - ow)) * max(0, min(cy + demi[1], oy + oh) - max(cy - demi[1], oy - oh))
                           for ox, oy, ow, oh in occupe)
            sc = -recouvre - 0.4 * np.hypot(dx, dy)
            if sc > score:
                meilleur, score = (dx, dy), sc
        dx, dy = meilleur
        ax.annotate(texte, (x, y), xytext=(dx * 72 / ax.figure.dpi, dy * 72 / ax.figure.dpi), textcoords="offset points", ha="center", va="center", zorder=6, **styles[style])
        occupe.append((px + dx, py + dy, demi[0], demi[1]))


# ------------------------------------------------------------------ 4. carte des coquillages (ACP)
def fig_carte():
    c = coquillages()
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0.05, 0.125, 0.60, 0.82])
    etu, jury = c[c.jeu == "etudiants"], c[c.jeu == "jury"]
    etiquettes = []  # (x, y, texte, style)
    for l, g in etu.groupby("lot"):  # liens entre coquillages d'un même lot
        if len(g) > 1:
            cx, cy = g.pc1.mean(), g.pc2.mean()
            for _, r in g.iterrows():
                ax.plot([cx, r.pc1], [cy, r.pc2], color=BORD, lw=2, zorder=1)
            ax.plot([cx], [cy], "o", ms=5, color=BORD, zorder=1.5)
            etiquettes.append((cx, cy, f"lot {l}", "lot"))
        else:
            etiquettes.append((g.pc1.iloc[0], g.pc2.iloc[0], f"lot {l}", "lot"))
    for _, r in etu.iterrows():
        ax.plot([r.pc1], [r.pc2], "o" if r.classe == "Bivalve" else "^", ms=15, color=couleur(r.ordre), mec=FOND, mew=2, zorder=3)
    for _, r in jury.iterrows():
        ax.plot([r.pc1], [r.pc2], "*", ms=23, color=FOND, mec=ENCRE, mew=2, zorder=4)
        etiquettes.append((r.pc1, r.pc2, f"jury {r.id_ind.replace('_', '·')}", "jury"))
    v1, v2 = c.var1.iloc[0], c.var2.iloc[0]
    ax.set_xlabel(f"axe 1 ({v1:.0%} de la variance)".replace("%", " %"), fontsize=pt(19))
    ax.set_ylabel(f"axe 2 ({v2:.0%})".replace("%", " %"), fontsize=pt(19))
    ax.tick_params(labelsize=pt(16))
    ax.margins(0.08)
    fig.canvas.draw()
    placer(ax, etiquettes, np.column_stack([c.pc1, c.pc2]))
    # légende à droite
    lx = fig.add_axes([0.68, 0.02, 0.31, 0.95])
    lx.set_xlim(0, 1), lx.set_ylim(1, 0), lx.set_axis_off()
    y = 0.07
    lx.text(0, y, "Une marque par coquillage", fontsize=pt(22), fontweight="bold", va="center")
    ordre_leg = etu.assign(_cl=(etu.classe != "Bivalve").astype(int)).sort_values(["_cl", "ordre"])[["classe", "ordre"]].drop_duplicates()
    for cl, g in ordre_leg.groupby("classe", sort=False):
        y += 0.066
        lx.plot([0.03], [y], "o" if cl == "Bivalve" else "^", ms=13, color=NEUTRE, mec="none")
        lx.text(0.085, y, NOM_CLASSE[cl], fontsize=pt(19), va="center", color=ENCRE, fontweight="bold")
        for _, r in g.iterrows():
            y += 0.05
            lx.plot([0.11], [y], "o" if cl == "Bivalve" else "^", ms=12, color=couleur(r.ordre), mec="none")
            lx.text(0.16, y, f"{r.ordre}  ·  {int((etu.ordre == r.ordre).sum())}", fontsize=pt(18), va="center", color=ENCRE2)
    y += 0.068
    lx.plot([0.03], [y], "*", ms=20, color=FOND, mec=ENCRE, mew=2)
    lx.text(0.085, y, "coquillage du jury (sans étiquette)", fontsize=pt(18), va="center", color=ENCRE)
    y += 0.075
    lx.text(0, y, "Lecture", fontsize=pt(19), fontweight="bold", va="center")
    for ligne in ("Position : moyenne des descriptions DINOv2", "de toutes les images du coquillage, sans", "aucune étiquette. Les traits relient les",
                  "coquillages d'un même lot. Le lot 20", "s'étale : il est le seul à mêler les ordres."):
        y += 0.044
        lx.text(0, y, ligne, fontsize=pt(17), va="center", color=ENCRE2)
    return enregistrer(fig, "carte")


# ------------------------------------------------------------------ 5. spectres de Fourier
def legende_ordres(fig, rect, etu, titre="Un trait par coquillage"):
    lx = fig.add_axes(rect)
    lx.set_xlim(0, 1), lx.set_ylim(1, 0), lx.set_axis_off()
    lx.text(0, 0.05, titre, fontsize=pt(19), fontweight="bold", va="center")
    y = 0.08
    ordre_leg = etu.assign(_cl=(etu.classe != "Bivalve").astype(int)).sort_values(["_cl", "ordre"])[["classe", "ordre"]].drop_duplicates()
    for cl, g in ordre_leg.groupby("classe", sort=False):
        y += 0.085
        lx.text(0, y, NOM_CLASSE[cl], fontsize=pt(18), va="center", color=ENCRE, fontweight="bold")
        for _, r in g.iterrows():
            y += 0.07
            lx.plot([0.02, 0.14], [y, y], color=couleur(r.ordre), lw=3.5, solid_capstyle="round")
            lx.text(0.2, y, r.ordre, fontsize=pt(17.5), va="center", color=ENCRE2)
    return lx, y


def fig_spectres():
    c = coquillages()
    etu = c[c.jeu == "etudiants"]
    sp = pd.read_csv(EXPLO / "spectres.csv", dtype={"id_ind": str})
    sp = sp[sp.jeu == "etudiants"].merge(etu[["id_ind", "classe", "ordre"]], on="id_ind")
    grands = [o for o, n in etu.ordre.value_counts().items() if n >= 5]
    L, H = 1664, 600
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    limite = {"200x200": 2.2, "200x500": 0.9, "200x1500": 0.4}  # en dessous : 3 dernières bandes, surtout le grain du capteur
    for k, g in enumerate(GROSS):
        ax = fig.add_axes([0.095 + k * 0.255, 0.2, 0.225, 0.64])
        d = sp[(sp.grossissement == g) & (sp.bande < 17)]
        ref = d.groupby("bande")["part_puissance"].mean()
        for o in grands:
            t = d[d.ordre == o].assign(r=lambda x: np.log2(x.part_puissance / x.bande.map(ref)))
            q = t.groupby("periode_um")["r"].agg(["mean", "min", "max"]).sort_index()
            ax.fill_between(q.index, q["min"], q["max"], color=couleur(o), alpha=0.13, lw=0)
            ax.plot(q.index, q["mean"], color=couleur(o), lw=3, solid_capstyle="round")
        ax.axhline(0, color=ENCRE3, lw=1.5, zorder=1)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_ylim(-1.6, 1.6)
        ax.set_yticks([-1, 0, 1], ["moitié", "moyenne", "double"] if k == 0 else [""] * 3)
        ticks = {"200x200": [50, 20, 10, 5], "200x500": [20, 10, 5, 2], "200x1500": [5, 2, 1, 0.5]}[g]
        ax.set_xticks(ticks, [f"{t:g}".replace(".", ",") for t in ticks])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.tick_params(labelsize=pt(16))
        ax.set_xlabel("taille des motifs (µm)", fontsize=pt(18))
        ax.set_title(NOM_GROSS[g], fontsize=pt(24), fontweight="bold", loc="left", pad=14, color=ENCRE)
        if k == 0:
            ax.set_ylabel("énergie, par rapport\nau spectre moyen", fontsize=pt(18))
    fig.text(0.095, 0.035, "← motifs grossiers", fontsize=pt(16), color=ENCRE3, ha="left")
    fig.text(0.82, 0.035, "motifs fins →", fontsize=pt(16), color=ENCRE3, ha="right")
    lx = fig.add_axes([0.86, 0.1, 0.14, 0.82])
    lx.set_xlim(0, 1), lx.set_ylim(1, 0), lx.set_axis_off()
    lx.text(0, 0.06, "Moyenne par ordre", fontsize=pt(19), fontweight="bold", va="center")
    y = 0.08
    for o in sorted(grands, key=lambda o: (etu[etu.ordre == o].classe.iloc[0] != "Bivalve", o)):
        y += 0.085
        lx.plot([0.02, 0.16], [y, y], color=couleur(o), lw=3.5, solid_capstyle="round")
        lx.text(0.22, y, o, fontsize=pt(17.5), va="center", color=ENCRE2)
    for k, t in enumerate(("Bande : étendue entre", "les coquillages de l'ordre.", "", "Ordres d'au moins", "5 coquillages.")):
        lx.text(0, y + 0.12 + k * 0.06, t, fontsize=pt(15.5), va="center", color=ENCRE3)
    return enregistrer(fig, "spectres")


# ------------------------------------------------------------------ 6. conditions de prise de vue par lot
def fig_technique():
    c = coquillages()
    etu = c[c.jeu == "etudiants"]
    im = pd.read_csv(EXPLO / "images.csv", dtype={"id_ind": str}).merge(c[["jeu", "id_ind", "lot", "ordre"]], on=["jeu", "id_ind"])
    rang = {o: i for i, o in enumerate(etu.assign(_cl=(etu.classe != "Bivalve").astype(int), _n=-etu.groupby("ordre")["id_ind"].transform("size"))
                                       .sort_values(["_cl", "_n", "ordre"])["ordre"].drop_duplicates())}
    lots = sorted(etu["lot"].unique(), key=lambda l: (l == 20, min(rang[o] for o in etu[etu.lot == l]["ordre"]), l))
    lots_jury = sorted(set(c[c.jeu == "jury"]["lot"]) - {20})
    colonnes = [("etudiants", l) for l in lots] + [("jury", l) for l in lots_jury] + [("jury", 20)]
    L, H = 1664, 620
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    rng = np.random.default_rng(0)
    for k, (col, nom, fmt) in enumerate((("luminosite", "Luminosité moyenne de l'image", "{:.0%}"), ("nettete", "Netteté (variance du laplacien, échelle log)", None))):
        ax = fig.add_axes([0.06, 0.56 - k * 0.46, 0.925, 0.35])
        for j, (jeu, l) in enumerate(colonnes):
            d = im[(im.jeu == jeu) & (im.lot == l)]
            if l == 20:
                ax.axvspan(j - 0.46, j + 0.46, color="#FDEBDD", zorder=0.5, lw=0)
            x = j + rng.uniform(-0.3, 0.3, len(d))
            coul = [couleur(o) if jeu == "etudiants" else NEUTRE for o in d.ordre]
            ax.scatter(x, d[col], s=20, c=coul, alpha=0.55, lw=0, zorder=2)
            ax.plot([j - 0.36, j + 0.36], [d[col].median()] * 2, color=ENCRE, lw=3, solid_capstyle="round", zorder=3)
        ax.set_xlim(-0.6, len(colonnes) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelsize=pt(16))
        ax.set_title(nom, fontsize=pt(20), fontweight="bold", loc="left", pad=8, color=ENCRE)
        if fmt:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}".replace("%", " %")))
        if k == 0:
            ax.set_xticks(range(len(colonnes)), [""] * len(colonnes))
        else:
            ax.set_xticks(range(len(colonnes)), [f"lot {l}" if jeu == "etudiants" else f"jury\nlot {l}" for jeu, l in colonnes], fontsize=pt(16.5))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: ""))
            ax.annotate("net", (-0.012, 0.97), xycoords="axes fraction", ha="right", va="top", fontsize=pt(16), color=ENCRE3)
            ax.annotate("flou", (-0.012, 0.03), xycoords="axes fraction", ha="right", va="bottom", fontsize=pt(16), color=ENCRE3)
    return enregistrer(fig, "technique")


# ------------------------------------------------------------------ 7. ressemblance entre coquillages
def _ordre_coquillages(c):
    etu = c[c.jeu == "etudiants"].copy()
    etu["_cl"] = (etu["classe"] != "Bivalve").astype(int)
    etu["_t"] = -etu.groupby("ordre")["id_ind"].transform("size")
    etu = etu.sort_values(["_cl", "_t", "ordre", "famille", "genre", "espece", "lot", "individu"])
    jury = c[c.jeu == "jury"].sort_values(["lot", "individu"])
    return pd.concat([etu, jury], ignore_index=True)


def cmap_divergent():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("nacre_div", ["#B03A6B", "#E9B9CB", "#F1EEE7", "#A9D3D8", "#136F7C"])


def fig_similarite():
    c = _ordre_coquillages(coquillages())
    sim = pd.read_csv(EXPLO / "similarite.csv", index_col=0)
    cles = (c.jeu + ":" + c.id_ind).tolist()
    S = sim.loc[cles, cles].to_numpy()
    n = len(c)
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    x0, y0, pas = 330, 54, 17.3
    cm = cmap_divergent()
    for i in range(n):
        for j in range(n):
            ax.add_patch(plt.Rectangle((x0 + j * pas + 0.8, y0 + i * pas + 0.8), pas - 1.6, pas - 1.6, fc=cm((S[i, j] + 1) / 2), ec="none"))
    # groupes par ordre (et jury)
    groupes, debut = [], 0
    cle = np.where(c.jeu == "jury", "jury", c.ordre)
    for i in range(1, n + 1):
        if i == n or cle[i] != cle[debut]:
            groupes.append((cle[debut], debut, i))
            debut = i
    for nom, a, b in groupes:
        ya, yb = y0 + a * pas + 3, y0 + b * pas - 3
        coul = ENCRE if nom == "jury" else couleur(nom)
        ax.plot([x0 - 14, x0 - 14], [ya, yb] if b - a > 1 else [(ya + yb) / 2] * 2, color=coul, lw=5, solid_capstyle="round")
        ax.text(x0 - 30, (ya + yb) / 2, "jury (sans étiquette)" if nom == "jury" else nom, fontsize=pt(17 if b - a > 1 else 14.5), ha="right", va="center",
                color=ENCRE, fontweight="bold" if b - a > 1 else "normal")
        ax.plot([x0 + a * pas + 3, x0 + b * pas - 3] if b - a > 1 else [x0 + (a + 0.5) * pas] * 2, [y0 - 12, y0 - 12], color=coul, lw=5, solid_capstyle="round")
        if a:
            ax.plot([x0 + a * pas, x0 + a * pas], [y0, y0 + n * pas], color=FOND, lw=3, zorder=3)
            ax.plot([x0, x0 + n * pas], [y0 + a * pas, y0 + a * pas], color=FOND, lw=3, zorder=3)
    for cl, g in c[c.jeu == "etudiants"].groupby("classe", sort=False):
        ya, yb = y0 + g.index.min() * pas + 6, y0 + (g.index.max() + 1) * pas - 6
        ax.plot([36, 36], [ya, yb], color=ENCRE, lw=4, solid_capstyle="round")
        ax.text(20, (ya + yb) / 2, NOM_CLASSE[cl], rotation=90, fontsize=pt(18), ha="center", va="center", fontweight="bold")
    # échelle de couleur et lecture
    xe, ye, we = x0 + n * pas + 70, 96, 300
    ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(xe, xe + we, ye + 16, ye), aspect="auto", cmap=cm, zorder=2)
    for v, t in ((-1, "opposés"), (0, "sans rapport"), (1, "identiques")):
        ax.text(xe + we * (v + 1) / 2, ye + 40, t, fontsize=pt(15.5), ha=("left", "center", "right")[v + 1], va="center", color=ENCRE3)
    ax.text(xe, ye - 24, "Ressemblance de deux coquillages", fontsize=pt(19), fontweight="bold", va="center")
    etu = c[c.jeu == "etudiants"]
    m = (etu.jeu == "etudiants").to_numpy()
    Se = S[: len(etu), : len(etu)]
    meme_lot = etu.lot.to_numpy()[:, None] == etu.lot.to_numpy()[None, :]
    meme_ordre = etu.ordre.to_numpy()[:, None] == etu.ordre.to_numpy()[None, :]
    hors = ~np.eye(len(etu), dtype=bool)
    lignes = [("même ordre, même lot", Se[meme_lot & meme_ordre & hors].mean()), ("même ordre, autre lot", Se[meme_ordre & ~meme_lot].mean()),
              ("autre ordre, même lot", Se[meme_lot & ~meme_ordre].mean()), ("autre ordre, autre lot", Se[~meme_ordre & ~meme_lot].mean())]
    ax.text(xe, ye + 110, "Ressemblance moyenne", fontsize=pt(19), fontweight="bold", va="center")
    for k, (t, v) in enumerate(lignes):
        yy = ye + 152 + k * 40
        ax.add_patch(plt.Rectangle((xe, yy - 13), 26, 26, fc=cm((v + 1) / 2), ec=BORD, lw=1))
        ax.text(xe + 40, yy, f"{v:+.2f}".replace(".", ",").replace("-", "−"), fontsize=pt(20), fontweight="bold", va="center")
        ax.text(xe + 118, yy, t, fontsize=pt(18), va="center", color=ENCRE2)
    lot_seul, ordre_seul = lignes[2][1], lignes[1][1]
    texte = ("Cosinus des descriptions moyennes", "(DINOv2-B, couche 6).", "", "L'ordre rapproche les coquillages, mais",
             f"le lot seul aussi : {lot_seul:+.2f}".replace(".", ",") + f" contre {ordre_seul:+.2f}".replace(".", ","),
             "pour l'ordre seul (6 paires, lot 20).", "D'où le juge « un lot entier tenu à l'écart ».")
    for k, t in enumerate(texte):
        ax.text(xe, ye + 326 + k * 28, t, fontsize=pt(17), va="center", color=ENCRE2)
    return enregistrer(fig, "similarite")


# ------------------------------------------------------------------ 8. le jury ressemble-t-il à ce que le modèle a vu ?
def fig_proximite():
    c = _ordre_coquillages(coquillages())
    sim = pd.read_csv(EXPLO / "similarite.csv", index_col=0)
    etu, jury = c[c.jeu == "etudiants"], c[c.jeu == "jury"]
    cle_e = ("etudiants:" + etu.id_ind).tolist()
    erreurs = set()
    for rid in ("R54", "R56"):
        f = Path("reports") / "preds" / f"{rid}.csv"
        if f.exists():
            p = pd.read_csv(f, dtype={"id_ind": str})
            erreurs |= set(p[p.evalue & (p.vrai != p.predit)]["id_ind"])
    lignes = []
    for _, r in etu.iterrows():  # plus proche coquillage d'un AUTRE lot : la situation du juge « un lot dehors »
        autres = etu[etu.lot != r.lot]
        s = sim.loc[f"etudiants:{r.id_ind}", ("etudiants:" + autres.id_ind).tolist()]
        v = autres.iloc[int(np.argmax(s.to_numpy()))]
        lignes.append(dict(jeu="etudiants", id_ind=r.id_ind, ordre=r.ordre, s=float(s.max()), voisin=v.id_ind, ordre_voisin=v.ordre, faux=r.id_ind in erreurs))
    for _, r in jury.iterrows():
        s = sim.loc[f"jury:{r.id_ind}", cle_e]
        v = etu.iloc[int(np.argmax(s.to_numpy()))]
        lignes.append(dict(jeu="jury", id_ind=r.id_ind, ordre="?", s=float(s.max()), voisin=v.id_ind, ordre_voisin=v.ordre, faux=False))
    d = pd.DataFrame(lignes)
    L, H = 1664, 560
    plt = _plt()
    fig = plt.figure(figsize=(L * PX, H * PX))
    filet(fig)
    ax = fig.add_axes([0.20, 0.17, 0.52, 0.70])
    e = d[d.jeu == "etudiants"].sort_values("s").reset_index(drop=True)
    rng = np.random.default_rng(1)
    ys = 1 + rng.uniform(-0.22, 0.22, len(e))
    for (_, r), y in zip(e.iterrows(), ys):
        if r.faux:
            ax.plot([r.s], [y], "o", ms=14.5, color=FOND, mec=couleur(r.ordre), mew=2.6, zorder=3)
            ax.plot([r.s], [y], "x", ms=6.5, color=ENCRE, mew=2.2, zorder=4)
        else:
            ax.plot([r.s], [y], "o", ms=16, color=couleur(r.ordre), mec=FOND, mew=2, zorder=3)
    j = d[d.jeu == "jury"].sort_values("s").reset_index(drop=True)
    haut = False
    for k, r in j.iterrows():  # deux étoiles voisines : l'une au-dessus, l'autre au-dessous
        haut = (not haut) if k and r.s - j.s.iloc[k - 1] < 0.04 else False
        y0 = 0.13 if haut else -0.13
        ax.plot([r.s], [y0], "*", ms=24, color=FOND, mec=ENCRE, mew=2, zorder=4)
        ax.annotate(r.id_ind.replace("_", "·"), (r.s, y0), xytext=(0, 23 if haut else -24), textcoords="offset points", ha="center", va="center", fontsize=pt(15.5), fontweight="bold")
    ax.set_ylim(-0.6, 1.55)
    ax.set_yticks([1, 0], ["27 coquillages étiquetés\n(plus proche coquillage\nd'un autre lot)", "5 coquillages du jury\n(plus proche coquillage\nétiqueté)"], fontsize=pt(17), color=ENCRE)
    ax.grid(axis="y", visible=False)
    ax.tick_params(labelsize=pt(16))
    for t in ax.get_yticklabels():
        t.set_fontsize(pt(17))
    ax.set_xlabel("ressemblance avec le coquillage le plus proche (cosinus)", fontsize=pt(18))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    lo = e.s.min()
    ax.axvspan(e.s.min(), e.s.max(), ymin=0.02, ymax=0.98, color="#F1EEE7", zorder=0.5, lw=0)
    # tableau de droite : voisin de chaque coquillage du jury
    lx = fig.add_axes([0.745, 0.08, 0.25, 0.84])
    lx.set_xlim(0, 1), lx.set_ylim(1, 0), lx.set_axis_off()
    lx.text(0, 0.06, "Plus proche voisin étiqueté", fontsize=pt(19), fontweight="bold", va="center")
    for k, r in d[d.jeu == "jury"].reset_index(drop=True).iterrows():
        y = 0.16 + k * 0.092
        lx.plot([0.03], [y], "*", ms=17, color=FOND, mec=ENCRE, mew=1.8)
        lx.text(0.09, y, r.id_ind.replace("_", "·"), fontsize=pt(17.5), fontweight="bold", va="center")
        lx.text(0.25, y, "→", fontsize=pt(17), va="center", color=ENCRE3)
        lx.plot([0.36], [y], "o", ms=11, color=couleur(r.ordre_voisin))
        lx.text(0.41, y, f"{r.voisin.replace('_', '·')}  {r.ordre_voisin}", fontsize=pt(17), va="center", color=ENCRE2)
        lx.text(0.99, y, f"{r.s:.2f}".replace(".", ","), fontsize=pt(17), va="center", ha="right", color=ENCRE)
    dans = int(((j.s >= e.s.min())).sum())
    for k, t in enumerate((f"{dans} coquillages du jury sur {len(j)} sont aussi", "proches du jeu étiqueté que le sont", "entre eux les lots étiquetés (bande", "grise) : pas plus dépaysants qu'un", "lot tenu à l'écart par le juge.")):
        lx.text(0, 0.755 + k * 0.054, t, fontsize=pt(16.5), va="center", color=ENCRE2)
    lx.plot([0.03], [0.655], "o", ms=13, color=FOND, mec=NEUTRE, mew=2.4)
    lx.plot([0.03], [0.655], "x", ms=6, color=ENCRE, mew=2)
    lx.text(0.09, 0.655, f"{len(erreurs & set(etu.id_ind))} erreurs de la référence (classe ou ordre)", fontsize=pt(16.5), va="center", color=ENCRE2)
    return enregistrer(fig, "proximite")


# ------------------------------------------------------------------ 9. nuancier : la couleur moyenne de chaque image
def fig_nuancier():
    c = coquillages()
    im = pd.read_csv(EXPLO / "images.csv", dtype={"id_ind": str})
    etu, jury = c[c.jeu == "etudiants"], c[c.jeu == "jury"]
    colonnes = [[("Pteriida", etu[etu.ordre == "Pteriida"])],
                [(o, etu[etu.ordre == o]) for o in ("Veneroida", "Ostreida", "Pectinida", "Unionoida")],
                [("Lepetellida", etu[etu.ordre == "Lepetellida"])], [("Trochida", etu[etu.ordre == "Trochida"])],
                [("Jury (sans étiquette)", jury)]]
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    larg_col, x_dep, bande, haut = 322, 34, 214, 30
    for k, groupes in enumerate(colonnes):
        x = x_dep + k * larg_col
        y = 44.0
        for nom, g in groupes:
            y += 20
            if not nom.startswith("Jury"):
                ax.plot([x + 8], [y], "o", ms=11, color=couleur(nom), mec="none")
                ax.text(x + 24, y, f"{nom}", fontsize=pt(18), va="center", fontweight="bold")
            else:
                ax.plot([x + 8], [y], "*", ms=16, color=FOND, mec=ENCRE, mew=1.8)
                ax.text(x + 24, y, nom, fontsize=pt(18), va="center", fontweight="bold")
            y += 12
            for _, r in g.sort_values(["lot", "individu"]).iterrows():
                y += 13
                ax.text(x + 56, y + haut / 2, r.id_ind.replace("_", "·"), fontsize=pt(16), va="center", ha="right",
                        color=ENCRE, fontweight="bold" if r.lot == 20 else "normal")
                d = im[(im.jeu == r.jeu) & (im.id_ind == r.id_ind)]
                parts = [d[d.grossissement == gr].sort_values("luminosite") for gr in GROSS]
                parts = [q for q in parts if len(q)]
                n = sum(len(q) for q in parts)
                w = (bande - 4 * (len(parts) - 1)) / max(n, 1)
                xx = x + 68
                for q in parts:
                    rgb = np.clip(q[["rouge", "vert", "bleu"]].to_numpy(), 0, 1)[None, :, :]
                    ax.imshow(rgb, extent=(xx, xx + w * len(q), y + haut, y), aspect="auto", interpolation="nearest", zorder=2)
                    xx += w * len(q) + 4
                y += haut
            y += 10
    ax.set_xlim(0, L), ax.set_ylim(H, 0)
    yb = H - 46
    ax.text(x_dep, yb, "Une bande par coquillage : la couleur moyenne de chacune de ses images, en trois blocs (×200, ×500, ×1500), de la plus sombre à la plus claire.",
            fontsize=pt(17), va="center", color=ENCRE2)
    ax.text(x_dep, yb + 26, "En gras : le lot 20, plus sombre et plus contrasté. La teinte change avec le taxon (ormeaux rosés), mais aussi avec le lot : indice utile et piège à la fois.",
            fontsize=pt(17), va="center", color=ENCRE3)
    return enregistrer(fig, "nuancier")


# ------------------------------------------------------------------ 10. une empreinte par coquillage
def fig_empreintes():
    """« Chaque nacre a une empreinte » : le spectre de texture de chaque coquillage, dessiné en éventail.
    Un éventail = un coquillage ; trois rangs = trois grossissements (×200 au centre, ×1500 au bord) ; de gauche à droite,
    des motifs grossiers aux motifs fins ; la couleur dit si le coquillage a plus ou moins d'énergie que le spectre moyen
    des coquillages étiquetés à cette taille de motif. Description seulement : aucun score."""
    from matplotlib.patches import Wedge

    c = coquillages()
    sp = pd.read_csv(EXPLO / "spectres.csv", dtype={"id_ind": str})
    sp = sp[sp.bande < 17]  # les 3 dernières bandes : surtout le grain du capteur (comme fig_spectres)
    ref = sp[sp.jeu == "etudiants"].groupby(["grossissement", "bande"]).part_puissance.mean().rename("moy")
    sp = sp.join(ref, on=["grossissement", "bande"])
    sp["v"] = np.clip(np.log2(sp.part_puissance / sp.moy), -1, 1)
    val = {k: g.set_index(["grossissement", "bande"]).v for k, g in sp.groupby(["jeu", "id_ind"])}
    cmap = cmap_divergent()
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    R, r0, pas_x = 54, 12, 131
    n_b, ep = 17, (R - r0) / 3

    def eventail(cx, cy, cle, R=R, r0=r0):
        e = (R - r0) / 3
        v = val[cle]
        for k, g in enumerate(GROSS):
            for b in range(n_b):
                t1, t2 = 180 + b * 180 / n_b, 180 + (b + 1) * 180 / n_b
                ax.add_patch(Wedge((cx, cy), r0 + (k + 1) * e, t1, t2, width=e, fc=cmap((v[(g, b)] + 1) / 2), ec=FOND, lw=0.7, zorder=2))
        ax.plot([cx - R, cx + R], [cy, cy], color=BORD, lw=1.5, zorder=3)

    def groupe(x0, cy, titre, ordre, ids, jeu="etudiants"):
        larg = (len(ids) - 1) * pas_x + 2 * R
        ax.plot([x0 - R, x0 - R + larg], [cy - R - 20, cy - R - 20], color=couleur(ordre) if ordre else NEUTRE, lw=3, solid_capstyle="round")
        ax.text(x0 - R, cy - R - 40, titre, fontsize=pt(17.5), fontweight="bold", va="center", color=ENCRE)
        for n, i in enumerate(ids):
            cx = x0 + n * pas_x
            eventail(cx, cy, (jeu, i))
            ax.text(cx, cy + 20, i.replace("_", "·"), fontsize=pt(15), ha="center", va="center", color=ENCRE2)
        return x0 + len(ids) * pas_x

    etu = c[c.jeu == "etudiants"]
    ids = lambda o: sorted(etu[etu.ordre == o].id_ind, key=lambda i: tuple(map(int, i.split("_"))))
    x0, saut = 46 + R, 22
    cy = 150
    x = groupe(x0, cy, "Lepetellida · ormeaux", "Lepetellida", ids("Lepetellida"))
    groupe(x + saut, cy, "Trochida", "Trochida", ids("Trochida"))
    cy = 318
    x = groupe(x0, cy, "Pteriida · huîtres perlières", "Pteriida", ids("Pteriida"))
    groupe(x + saut, cy, "Veneroida", "Veneroida", ids("Veneroida"))
    cy = 486
    x = x0
    for o in ("Unionoida", "Ostreida", "Pectinida"):
        x = groupe(x, cy, o, o, ids(o)) + saut + 26
    jury = sorted(c[c.jeu == "jury"].id_ind, key=lambda i: tuple(map(int, i.split("_"))))
    groupe(x, cy, "Jury · ordre à trouver", None, jury, jeu="jury")
    # comment lire : un éventail agrandi
    cxl, cyl, Rl, r0l = 1436, 506, 84, 18
    halo(ax, cxl - 180, cyl - 128, 360, 170, alpha=0.3)
    eventail(cxl, cyl, ("etudiants", "13_1"), R=Rl, r0=r0l)
    el = (Rl - r0l) / 3
    for k, g in enumerate(GROSS):
        ax.text(cxl, cyl - r0l - (k + 0.5) * el, NOM_GROSS[g], fontsize=pt(11.5), ha="center", va="center", color=ENCRE, fontweight="bold", zorder=4)
    ax.text(cxl, cyl - Rl - 26, "Comment lire (ici 13·1)", fontsize=pt(17.5), fontweight="bold", ha="center", va="center", color=ENCRE)
    ax.text(cxl - Rl, cyl + 20, "motifs grossiers", fontsize=pt(14), ha="center", va="center", color=ENCRE3)
    ax.text(cxl + Rl, cyl + 20, "motifs fins", fontsize=pt(14), ha="center", va="center", color=ENCRE3)
    ax.annotate("", (cxl + Rl - 56, cyl + 20), (cxl - Rl + 72, cyl + 20), arrowprops=dict(arrowstyle="->", color=BORD, lw=2))
    # échelle de couleur
    xb, yb, lb = 46, H - 44, 300
    ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(xb, xb + lb, yb + 8, yb - 8), cmap=cmap, aspect="auto", zorder=2)
    for q, t, ha in ((0, "moitié", "left"), (0.5, "comme la moyenne", "center"), (1, "double", "right")):
        ax.text(xb + q * lb, yb + 26, t, fontsize=pt(13.5), ha=ha, va="center", color=ENCRE3)
    ax.text(xb + lb + 40, yb, "Énergie de la texture à chaque taille de motif, par rapport au spectre moyen des 27 coquillages étiquetés.",
            fontsize=pt(15), va="center", color=ENCRE2)
    ax.text(xb + lb + 40, yb + 26, "Un éventail par coquillage, une nervure par taille de motif, un rang par grossissement. Description, sans étiquette ni score.",
            fontsize=pt(13.5), va="center", color=ENCRE3)
    return enregistrer(fig, "empreintes")


# ------------------------------------------------------------------ 11. la réflectance macro, angle par angle
def lab_vers_rvb(L, a, b) -> tuple:
    """CIE Lab (D65) vers sRGB dans [0, 1]."""
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    f = lambda t: t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787
    X, Y, Z = 0.95047 * f(fx), f(fy), 1.08883 * f(fz)
    lin = np.array([3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.2040 * Y + 1.0570 * Z])
    lin = np.clip(lin, 0, 1)
    return tuple(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055))


def fig_reflets():
    """Les six coquillages photographiés en réflectance (lot 20), un par ligne : la couleur moyenne mesurée à chacun des dix
    angles d'éclairage, la chroma en fonction de l'angle, et l'indice d'iridescence que la règle macro utilise.
    Lecture de reports/macro_couleur_angle.csv ; description, aucun score."""
    from matplotlib.patches import Polygon

    f = Path("reports") / "macro_couleur_angle.csv"
    if not f.exists():
        print("rien à tracer pour reflets (", f, "absent )")
        return None
    m = pd.read_csv(f, dtype={"id_ind": str})
    noms = {"20_5": ("Haliotis", "ormeau"), "20_6": ("jury", "à identifier"), "20_1": ("Ostreida", "huître"), "20_3": ("Monodonta", "Trochida, témoin du jury"),
            "20_4": ("Calliostoma", "Trochida"), "20_2": ("Anomia", "Pectinida")}
    irid = m.groupby("id_ind").iridescence.first().sort_values(ascending=False)
    L, H = 1664, 620
    plt, fig, ax = toile(L, H)
    filet(fig)
    x_c, T, gap, x_s, w_s, x_i, w_i, y0, pas = 330, 56, 8, 1024, 290, 1378, 222, 108, 76
    ax.text(x_c, 52, "Couleur moyenne à chaque angle d'éclairage", fontsize=pt(17.5), fontweight="bold", va="center")
    ax.text(x_s, 52, "Chroma selon l'angle", fontsize=pt(17.5), fontweight="bold", va="center")
    ax.text(x_i, 52, "Indice d'iridescence", fontsize=pt(17.5), fontweight="bold", va="center")
    angles = sorted(m.angle_illumination.unique())
    for k, a in enumerate(angles):
        ax.text(x_c + k * (T + gap) + T / 2, 84, f"{int(a)}°", fontsize=pt(13.5), ha="center", va="center", color=ENCRE3)
    c_max, i_max = m.chroma_moy.max() * 1.08, 11.5
    for n, (i, v) in enumerate(irid.items()):
        y = y0 + n * pas
        d = m[m.id_ind == i].sort_values("angle_illumination")
        ordre = d.ordre.iloc[0] if d.ordre.iloc[0] in COULEUR_ORDRE else None
        ax.plot([48], [y + T / 2], "*" if i == "20_6" else "o", ms=17 if i == "20_6" else 13, color=FOND if i == "20_6" else couleur(ordre), mec=ENCRE if i == "20_6" else FOND, mew=1.8)
        ax.text(70, y + T / 2 - 11, i.replace("_", "·") + "  " + noms[i][0], fontsize=pt(18), fontweight="bold", va="center", color=ENCRE)
        ax.text(70, y + T / 2 + 14, noms[i][1], fontsize=pt(14.5), va="center", color=ENCRE3)
        for k, (_, r) in enumerate(d.iterrows()):
            boite(ax, x_c + k * (T + gap), y, T, T, fc=lab_vers_rvb(r.L_moy, r.a_moy, r.b_moy), ec=BORD, lw=1.2, r=9, zorder=2)
        # chroma : nappe irisée sous la courbe
        xs = x_s + (d.angle_illumination.to_numpy() / 90) * w_s
        ys = y + T - d.chroma_moy.to_numpy() / c_max * T
        nappe = ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(x_s, x_s + w_s, y + T, y), aspect="auto", cmap=cmap_iris(), zorder=2)
        poly = Polygon(np.column_stack([np.r_[xs[0], xs, xs[-1]], np.r_[y + T, ys, y + T]]), transform=ax.transData, fc="none", ec="none")
        ax.add_patch(poly)
        nappe.set_clip_path(poly)
        ax.plot(xs, ys, color=ENCRE, lw=2, zorder=3, solid_capstyle="round")
        ax.plot([x_s, x_s + w_s], [y + T, y + T], color=BORD, lw=1.5, zorder=1)
        k_max = int(np.argmax(d.chroma_moy.to_numpy()))
        if d.chroma_moy.max() > 8:
            ax.plot([xs[k_max]], [ys[k_max]], "o", ms=7, color=ENCRE, mec=FOND, mew=1.5, zorder=4)
            ax.text(xs[k_max], ys[k_max] - 15, f"{int(d.angle_illumination.iloc[k_max])}°", fontsize=pt(13), ha="center", va="center", color=ENCRE2)
        # indice d'iridescence
        ax.plot([x_i, x_i + w_i], [y + T / 2, y + T / 2], color=GRILLE, lw=10, solid_capstyle="round", zorder=1)
        ax.plot([x_i, x_i + w_i * v / i_max], [y + T / 2, y + T / 2], color=couleur(ordre) if ordre else ENCRE2, lw=10, solid_capstyle="round", zorder=2)
        ax.text(x_i + w_i * v / i_max + 16, y + T / 2, f"{v:.1f}".replace(".", ","), fontsize=pt(17), fontweight="bold", va="center", color=ENCRE)
    yb = y0 + len(irid) * pas - (pas - T)
    seuil = 4.33
    xs_ = x_i + w_i * seuil / i_max
    ax.plot([xs_, xs_], [y0 - 8, yb + 8], color=ENCRE, lw=1.6, ls=(0, (4, 3)), zorder=3)
    ax.text(xs_, yb + 22, "seuil de la règle : 4,3", fontsize=pt(13.5), ha="center", va="center", color=ENCRE2)
    ax.text(x_s, yb + 22, "0°", fontsize=pt(13), ha="center", va="center", color=ENCRE3)
    ax.text(x_s + w_s, yb + 22, "90°", fontsize=pt(13), ha="center", va="center", color=ENCRE3)
    ax.text(40, H - 16, "Six coquillages du lot 20 photographiés sous dix angles d'éclairage. Carrés : couleur moyenne de la nacre, convertie telle quelle (valeurs relatives, sans étalonnage). "
            "Deux coquillages s'allument entre 40° et 50° : l'ormeau, et 20·6 du jury.", fontsize=pt(14), va="center", color=ENCRE3)
    return enregistrer(fig, "reflets")


FIGS = {"jeu": fig_jeu, "lots": fig_lots, "galerie": fig_galerie, "carte": fig_carte, "spectres": fig_spectres,
        "technique": fig_technique, "similarite": fig_similarite, "proximite": fig_proximite, "nuancier": fig_nuancier, "empreintes": fig_empreintes, "reflets": fig_reflets}


def main(noms: list[str]) -> None:
    for n in noms or list(FIGS):
        FIGS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
