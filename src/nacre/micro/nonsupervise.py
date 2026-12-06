"""T11 : que voit-on sans étiquettes ? (question 6 du sujet)

À partir d'un cache de features, une ligne par coquillage (moyenne de ses images, centrée-réduite) :
- regroupement hiérarchique (cosinus, lien moyen) -> dendrogramme coloré par ordre, lot affiché ;
- accord entre groupes trouvés et taxons / lots (ARI, NMI) pour k = nombre de classes, d'ordres, de lots ;
- projection ACP 2D des coquillages (référence + jury en étoiles) ;
- silhouette par niveau : les coquillages d'un même taxon sont-ils plus proches entre eux que des autres ?
Sorties : reports/figures/nonsup_*.png et reports/nonsupervise.csv.

    PYTHONPATH=src python -m nacre.micro.nonsupervise --racine <...>/dataset_etudiants --cache ~/work/cache --cache-jury ~/work/cache/jury
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.common import style
from nacre.data import INCONNU, charger_tableau, table_individus

from .experiences import charger_spec, par_coquillage



def _norme(Z):
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def main() -> None:
    plt = style.appliquer()
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--cache-jury", type=Path, default=None)
    p.add_argument("--spec", default="dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous")
    p.add_argument("--sortie", type=Path, default=Path("reports"))
    a = p.parse_args()
    nom = a.spec.replace(":", "_").replace("tile224-", "")
    fig_dir = a.sortie / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ind = table_individus(charger_tableau(a.racine)).set_index("id_ind")
    meta, X = par_coquillage(*charger_spec(a.cache, a.spec))
    ids = meta["id_ind"].to_numpy()
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = _norme((X - mu) / sd)
    info = ind.reindex(ids)
    etiquette = [f"{i}  {info.loc[i, 'ordre']}" + (f" / {info.loc[i, 'genre']}" if info.loc[i, "genre"] != INCONNU else "") for i in ids]
    ordres = sorted(info["ordre"].unique())
    coul = {o: style.couleur_ordre(o) for o in ordres}

    # Dendrogramme
    L = linkage(Z, method="average", metric="cosine")
    fig, ax = plt.subplots(figsize=(8, 8))
    d = dendrogram(L, labels=etiquette, orientation="left", ax=ax, color_threshold=0, above_threshold_color="#888888")
    # Identité par une pastille colorée à côté du texte (le texte reste en encre de texte).
    for k, t in enumerate(ax.get_ymajorticklabels()):
        t.set_fontsize(9)
        ax.plot([0], [5 + 10 * k], marker="o", markersize=7, color=coul[t.get_text().split()[1]], clip_on=False, zorder=5)
    ax.tick_params(axis="y", pad=10)
    ax.grid(False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=coul[o], label=o) for o in ordres], loc="upper left", fontsize=8)
    ax.set_xlabel("distance cosinus (lien moyen)")
    ax.set_title("Regroupement des coquillages sans étiquettes\n(id = lot_individu ; couleur = ordre)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / f"nonsup_dendrogramme_{nom}.png", dpi=150)
    plt.close(fig)

    # Accord groupes / taxons / lots
    lignes = []
    for niveau in ("classe", "ordre", "famille", "lot"):
        vrai = info[niveau].astype(str).to_numpy()
        connu = vrai != INCONNU
        k = len(set(vrai[connu]))
        groupes = fcluster(L, t=k, criterion="maxclust")
        lignes.append({"features": a.spec, "reference": niveau, "k": k, "n": int(connu.sum()),
                       "ARI": round(adjusted_rand_score(vrai[connu], groupes[connu]), 3),
                       "NMI": round(normalized_mutual_info_score(vrai[connu], groupes[connu]), 3),
                       "silhouette": round(float(silhouette_score(Z[connu], vrai[connu], metric="cosine")), 3) if 1 < k < connu.sum() else np.nan})
    # Plus proche voisin de chaque coquillage : même ordre ? même lot ?
    S = Z @ Z.T
    np.fill_diagonal(S, -np.inf)
    ppv = S.argmax(axis=1)
    lots = info["lot"].to_numpy()
    lignes.append({"features": a.spec, "reference": "plus proche voisin : même ordre", "n": len(ids),
                   "part": round(float((info["ordre"].to_numpy()[ppv] == info["ordre"].to_numpy()).mean()), 3)})
    lignes.append({"features": a.spec, "reference": "plus proche voisin : même lot", "n": len(ids),
                   "part": round(float((lots[ppv] == lots).mean()), 3)})
    S2 = np.where(lots[:, None] != lots[None, :], S, -np.inf)
    ppv2 = S2.argmax(axis=1)
    lignes.append({"features": a.spec, "reference": "plus proche voisin HORS LOT : même ordre", "n": len(ids),
                   "part": round(float((info["ordre"].to_numpy()[ppv2] == info["ordre"].to_numpy()).mean()), 3)})
    lignes.append({"features": a.spec, "reference": "plus proche voisin HORS LOT : même classe", "n": len(ids),
                   "part": round(float((info["classe"].to_numpy()[ppv2] == info["classe"].to_numpy()).mean()), 3)})
    res = pd.DataFrame(lignes)
    fichier = a.sortie / "nonsupervise.csv"
    if fichier.exists():
        ancien = pd.read_csv(fichier)
        res = pd.concat([ancien[ancien["features"] != a.spec], res])
    res.to_csv(fichier, index=False)
    print(res.to_string())

    # ACP 2D
    acp = PCA(2, random_state=0).fit(Z)
    C = acp.transform(Z)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for o in ordres:
        m = (info["ordre"] == o).to_numpy()
        ax.scatter(C[m, 0], C[m, 1], s=80, color=coul[o], label=o, edgecolor=style.SURFACE, linewidth=1.2)
    for (x, y), i in zip(C, ids):
        ax.annotate(i, (x, y), fontsize=7, xytext=(4, 3), textcoords="offset points", color=style.ENCRE2)
    if a.cache_jury:
        mj, Xj = par_coquillage(*charger_spec(a.cache_jury, a.spec))
        Cj = acp.transform(_norme((Xj - mu) / sd))
        ax.scatter(Cj[:, 0], Cj[:, 1], s=220, marker="*", color=style.ENCRE, edgecolor=style.SURFACE, linewidth=1, label="jury (sans étiquette)", zorder=3)
        for (x, y), i in zip(Cj, mj["id_ind"]):
            ax.annotate(i, (x, y), fontsize=8, xytext=(6, 5), textcoords="offset points", weight="bold")
    v = acp.explained_variance_ratio_
    ax.set_xlabel(f"axe 1 ({v[0]:.0%} de la variance)")
    ax.set_ylabel(f"axe 2 ({v[1]:.0%})")
    ax.set_title("Coquillages dans l'espace des features (ACP, sans étiquettes)", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"nonsup_acp_{nom}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
