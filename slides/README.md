# Diaporama du pitch (LaTeX Beamer)

- `recit_combine.tex` : le diaporama, une ligne par diapo (`\diapo{nom}` appelle `diapos/nom.tex`). Déplacer une ligne déplace la diapo.
- `recit_court.tex` : la version courte (10 minutes, 16 diapos ; le reste en annexe). Ses diapos propres commencent par `court-`.
- `diapos/` : une diapo par fichier. `recit.sty` (appel des diapos, sur-titre d'étape) et `nacre.sty` (thème sobre) : la mise en forme.
- `figures/` : graphiques et vignettes, produits par `python scripts/figures_pitch.py` à partir des fichiers de `reports/` (aucun calcul de modèle).
- Compilateur : pdfLaTeX, deux passes. Sur Overleaf, le document principal est `recit_combine.tex`.
- En local (MiKTeX) : `pdflatex --disable-installer recit_combine.tex`, pour ne rien télécharger. Sans le paquet `fontaxes`, la police est Helvetica au lieu de Fira Sans ; la mise en page ne change pas.
- `recit_combine.pdf` : dernier PDF compilé ici, pour relecture.
