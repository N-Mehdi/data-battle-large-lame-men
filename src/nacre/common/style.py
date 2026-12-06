"""Style commun des figures : palette catégorielle validée (ordre fixe), encres de texte, axes discrets.

La couleur suit l'entité (un ordre taxonomique garde la même couleur dans toutes les figures), jamais son rang.
Le texte reste dans les encres de texte ; l'identité est portée par une marque colorée à côté.
"""

from __future__ import annotations

SERIE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ENCRE, ENCRE2, GRILLE, AXE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

COULEUR_ORDRE = {"Lepetellida": SERIE[0], "Pteriida": SERIE[1], "Trochida": SERIE[2], "Veneroida": SERIE[3],
                 "Unionoida": SERIE[4], "Ostreida": SERIE[5], "Pectinida": SERIE[6]}
COULEUR_CLASSE = {"Gasteropode": SERIE[0], "Bivalve": SERIE[1]}
COULEUR_SPLIT = {"lot": SERIE[0], "ind": SERIE[1]}


def appliquer():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": ENCRE, "axes.labelcolor": ENCRE2, "xtick.color": ENCRE2, "ytick.color": ENCRE2,
        "axes.edgecolor": AXE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 150,
    })
    return plt


def couleur_ordre(ordre: str) -> str:
    return COULEUR_ORDRE.get(ordre, ENCRE2)
