"""Figures dédiées aux diapos : une idée par figure, texte lisible à 1920 x 1080, palette commune.

Lancer : PYTHONPATH=src python -m nacre.eval.figures_diapo   (lit reports/*.csv, écrit reports/figures/diapo_*.png)
Les tailles sont en pixels de diapo (dpi 100), enregistrées en double résolution.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nacre.common.style import AXE, COULEUR_SPLIT, ENCRE, ENCRE2, GRILLE, appliquer, couleur_ordre
from nacre.eval.comparaisons import REFERENCE

PX = 1 / 100  # pouces par pixel de diapo
NOM_SPLIT = {"lot": "un lot entier laissé de côté (référence)", "ind": "un coquillage laissé de côté"}


def _plt(taille: int = 18):
    plt = appliquer()
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": taille,
                         "axes.labelsize": taille, "xtick.labelsize": taille, "ytick.labelsize": taille,
                         "legend.fontsize": taille})
    return plt


def niveaux(res: pd.DataFrame, sortie: Path, largeur: int = 1470, hauteur: int = 530) -> None:
    """Balanced accuracy par niveau taxonomique, option de référence, deux découpages, intervalle à 95 %."""
    plt = _plt()
    ref = res[(res.features == REFERENCE[0]) & (res.classifieur == REFERENCE[1]) & res.split.isin(["lot", "ind"])]
    ref = ref.drop_duplicates(["niveau", "split"], keep="first")
    ordre = ["classe", "ordre", "famille", "genre", "espece"]
    fig, ax = plt.subplots(figsize=(largeur * PX, hauteur * PX))
    for i, niv in enumerate(ordre):
        for split, dx in (("lot", -0.13), ("ind", 0.13)):
            r = ref[(ref.niveau == niv) & (ref.split == split)]
            if r.empty:
                continue
            r = r.iloc[0]
            c = COULEUR_SPLIT[split]
            ax.plot([i + dx, i + dx], [r.ic_bas, r.ic_haut], color=c, lw=4, alpha=0.45, solid_capstyle="round")
            ax.plot(i + dx, r.bal_acc, "o", color=c, ms=15, mec="white", mew=2)
            ax.annotate(f"{r.bal_acc:.2f}".replace(".", ","), (i + dx, r.bal_acc), xytext=(12 if dx > 0 else -12, 0),
                        textcoords="offset points", ha="left" if dx > 0 else "right", va="center",
                        color=ENCRE, fontweight="bold")
            ax.plot([i + dx - 0.1, i + dx + 0.1], [r.hasard, r.hasard], color=ENCRE2, lw=2)
        n = ref[ref.niveau == niv].n_ind.max()
    ax.annotate("hasard", (0 - 0.13 - 0.1, 0.5), xytext=(-8, 0), textcoords="offset points", ha="right",
                va="center", color=ENCRE2)
    ax.annotate("par lot : non mesurable\n(une espèce = un lot)", (4 - 0.13, 0.72), ha="right", va="center",
                color=ENCRE2, fontsize=17.5)
    etiquettes = []
    for niv in ordre:
        r = ref[ref.niveau == niv]
        nl = r[r.split == "lot"].n_ind.max() if (r.split == "lot").any() else None
        ni = r[r.split == "ind"].n_ind.max()
        nom = {"espece": "espèce"}.get(niv, niv)
        etiquettes.append(f"{nom}\n{ni} coquillages" + (f"\n({nl} par lot)" if nl and nl != ni else "\n"))
    ax.set_xticks(range(len(ordre)), etiquettes)
    ax.set_xlim(-0.6, len(ordre) - 0.45)
    ax.set_ylim(0.15, 1.04)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["0,25", "0,50", "0,75", "1,00"])
    ax.set_ylabel("balanced accuracy par coquillage")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    for split in ("lot", "ind"):
        ax.plot([], [], "o", color=COULEUR_SPLIT[split], ms=13, label=NOM_SPLIT[split])
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handletextpad=0.3, columnspacing=2)
    fig.tight_layout()
    fig.savefig(sortie, dpi=200)
    plt.close(fig)


def comparaisons(comp: pd.DataFrame, sortie: Path, largeur: int = 880, hauteur: int = 528) -> None:
    """Toutes les comparaisons appariées à l'option de référence, triées : presque toutes contiennent zéro."""
    plt = _plt()
    c = comp.sort_values("difference").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(largeur * PX, hauteur * PX))
    for i, r in c.iterrows():
        coul = COULEUR_SPLIT["lot"] if r.net else AXE
        ax.plot([i, i], [r.ic_bas, r.ic_haut], color=coul, lw=2.2 if r.net else 1.6, solid_capstyle="round")
    ax.scatter(c.index[~c.net], c.difference[~c.net], s=14, color=ENCRE2, zorder=3)
    ax.scatter(c.index[c.net], c.difference[c.net], s=110, color=COULEUR_SPLIT["lot"], zorder=4, edgecolor="white", lw=2)
    ax.axhline(0, color=ENCRE, lw=1.5)
    nets = c[c.net]
    bas = min(-0.46, float(c["ic_bas"].min()) - 0.05)  # tout l'intervalle le plus bas reste visible
    if len(nets):
        ax.annotate(f"en bleu : les {len(nets)} écarts nets, tous sous zéro",
                    (len(c) * 0.09, bas + 0.06), ha="left", va="center", color=ENCRE, fontsize=17.5)
    ax.annotate("option meilleure que la référence", (len(c) - 1, 0.30), ha="right", va="center", color=ENCRE2, fontsize=17.5)
    ax.annotate("option moins bonne", (len(c) - 1, -0.22), ha="right", va="center", color=ENCRE2, fontsize=17.5)
    ax.set_xlim(-4, len(c) + 3)
    ax.set_ylim(bas, 0.36)
    ax.set_yticks([-0.4, -0.2, 0, 0.2], ["−0,4", "−0,2", "0", "+0,2"])
    ax.set_xticks([])
    ax.set_xlabel(f"{len(c)} comparaisons appariées, triées (trait : intervalle à 95 %)")
    ax.set_ylabel("écart de balanced accuracy")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(sortie, dpi=200)
    plt.close(fig)


def macro(mac: pd.DataFrame, sortie: Path, largeur: int = 880, hauteur: int = 528) -> None:
    """Chroma moyenne de la pièce en fonction de l'angle d'éclairage, un trait par coquillage du lot 20."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(largeur * PX, hauteur * PX))
    noms = {"20_1": "20_1 huître", "20_2": "20_2 anomie", "20_3": "20_3 Monodonta", "20_4": "20_4 Calliostoma",
            "20_5": "20_5 ormeau", "20_6": "20_6 (jury)"}
    pos = {"20_6": 6.7, "20_5": 5.75, "20_4": 4.85, "20_2": 4.0, "20_1": 3.15, "20_3": 2.3}
    for ident, g in mac.groupby("id_ind"):
        g = g.sort_values("angle_illumination")
        jury = "jury" in str(g.jeu.iloc[0])
        coul = ENCRE if jury else couleur_ordre(g.ordre.iloc[0])
        fort = ident in ("20_5", "20_6")
        ax.plot(g.angle_illumination, g.chroma_moy, color=coul, lw=4 if fort else 2.5, ls="--" if jury else "-",
                marker="o", ms=9 if fort else 7, mec="white", mew=1.5)
        ax.annotate(noms.get(ident, ident), (90, pos.get(ident, g.chroma_moy.iloc[-1])), xytext=(14, 0),
                    textcoords="offset points", va="center", color=ENCRE if fort else ENCRE2,
                    fontweight="bold" if fort else "normal", fontsize=17.5)
    ax.set_xlim(-3, 140)
    ax.set_xticks(range(0, 91, 10))
    ax.set_xlabel("angle d'éclairage (degrés)", loc="left")
    ax.set_ylabel("chroma moyenne de la pièce (CIELAB)")
    ax.spines["bottom"].set_bounds(0, 90)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(sortie, dpi=200)
    plt.close(fig)


def abstention(det: pd.DataFrame, sortie: Path, largeur: int = 880, hauteur: int = 528) -> None:
    """Ensembles conformes à 90 %, lot tenu à l'écart : ce que le modèle fait de chaque coquillage, par niveau."""
    plt = _plt()
    e = det[det["evalue"]]
    ordre = ["classe", "ordre", "famille", "genre"]
    noms = ["tranché, juste", "tranché, faux", "hésite entre plusieurs taxons", "aucun taxon retenu"]
    couleurs, encres = ["#008a17", "#ec4647", "#f2a600", "#c2c2c2"], ["white", "white", "#0b0b0b", "#0b0b0b"]
    fig, ax = plt.subplots(figsize=(largeur * PX, hauteur * PX))
    for i, niv in enumerate(ordre):
        d = e[e["niveau"] == niv]
        n = [int(((d.taille == 1) & d.couvert).sum()), int(((d.taille == 1) & ~d.couvert).sum()),
             int((d.taille > 1).sum()), int((d.taille == 0).sum())]
        gauche = 0.0
        for k, v in enumerate(n):
            if not v:
                continue
            part = v / len(d)
            ax.barh(i, part - 0.006, left=gauche + 0.003, height=0.56, color=couleurs[k])
            if part > 0.05:
                ax.text(gauche + part / 2, i, str(v), ha="center", va="center", color=encres[k], fontweight="bold")
            gauche += part
        ax.text(-0.02, i, f"{niv}\n{len(d)} coquillages", ha="right", va="center", color=ENCRE, linespacing=1.15)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=c, label=t) for c, t in zip(couleurs, noms)], loc="lower left", bbox_to_anchor=(-0.26, 1.0),
              ncol=2, frameon=False, handlelength=1.1, columnspacing=1.4, labelcolor=ENCRE2)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(ordre) - 0.5, -0.5)
    ax.set_xticks([0, 0.5, 1], ["0 %", "50 %", "100 %"])
    ax.set_yticks([])
    ax.set_xlabel("part des coquillages (nombre dans chaque barre)")
    ax.grid(visible=False)
    ax.tick_params(length=0)
    for cote in ("left", "top", "right"):
        ax.spines[cote].set_visible(False)
    fig.subplots_adjust(left=0.23, right=0.94, top=0.80, bottom=0.17)
    fig.savefig(sortie, dpi=200)
    plt.close(fig)


def main(depot: str = ".") -> None:
    d = Path(depot)
    fig = d / "reports" / "figures"
    niveaux(pd.read_csv(d / "reports" / "results.csv"), fig / "diapo_niveaux.png")
    comparaisons(pd.read_csv(d / "reports" / "comparaisons.csv"), fig / "diapo_comparaisons.png")
    macro(pd.read_csv(d / "reports" / "macro_couleur_angle.csv"), fig / "diapo_macro.png")
    if (d / "reports" / "abstention_coquillages.csv").exists():
        abstention(pd.read_csv(d / "reports" / "abstention_coquillages.csv"), fig / "diapo_abstention.png")
    print("écrit :", ", ".join(p.name for p in sorted(fig.glob("diapo_*.png"))))


if __name__ == "__main__":
    main()
