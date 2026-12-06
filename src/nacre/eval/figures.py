"""Figures de synthèse construites à partir de memory/RESULTS.md et reports/preds/ (aucun recalcul).

    PYTHONPATH=src python -m nacre.eval.figures            # carte des options (T14) + matrices de confusion
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.common import style


def lire_results(depot: Path = Path(".")) -> pd.DataFrame:
    lignes = []
    for l in (depot / "memory" / "RESULTS.md").read_text(encoding="utf-8").splitlines():
        if not l.startswith("| R"):
            continue
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) > 13:  # un « | » dans le nom du classifieur (ex. « P(ordre | classe) ») : on recolle la colonne
            c = c[:5] + [" | ".join(c[5:len(c) - 7])] + c[len(c) - 7:]
        m = re.match(r"([\d.]+)(?: \[([\d.]+)–([\d.]+)\])?", c[9])
        h = re.search(r"hasard ([\d.]+)", c[12])
        lignes.append(dict(id=c[0], quand=c[1], role=c[2], modalite=c[3], features=c[4], classifieur=c[5], niveau=c[6],
                           split=c[7], n_ind=int(c[8]), bal_acc=float(m.group(1)),
                           ic_bas=float(m.group(2)) if m.group(2) else np.nan, ic_haut=float(m.group(3)) if m.group(3) else np.nan,
                           f1=float(c[10]), commit=c[11], note=c[12], hasard=float(h.group(1)) if h else np.nan))
    return pd.DataFrame(lignes)


def _nom_option(r) -> str:
    f = r.features.replace("tile224-", "").replace("r1-n16-", "")
    suffixe = " · par coquillage" if "une ligne par coquillage" in r.note else ""
    prefixe = "macro, 5 coquillages · " if r.modalite == "macro" else ""
    return f"{prefixe}{f} · {r.classifieur}{suffixe}"


def carte_options(res: pd.DataFrame, niveau: str, sortie: Path, titre: str | None = None) -> None:
    """Une ligne par option testée : balanced accuracy et IC95, par lot (référence) et par coquillage."""
    plt = style.appliquer()
    d = res[(res["niveau"] == niveau) & res["split"].isin(["lot", "ind"]) & ~res["note"].str.contains("SONDE")].copy()
    d["option"] = d.apply(_nom_option, axis=1)
    d = d.drop_duplicates(["option", "split"], keep="last")
    ordre = (d[d["split"] == "lot"].set_index("option")["bal_acc"]
             .reindex(d["option"].unique()).fillna(-1).sort_values(kind="stable").index.tolist())
    y = {o: k for k, o in enumerate(ordre)}
    fig, ax = plt.subplots(figsize=(9, 0.26 * len(ordre) + 1.6))
    for split, dy, nom in (("lot", 0.16, "un lot entier laissé de côté (référence)"), ("ind", -0.16, "un coquillage laissé de côté")):
        s = d[d["split"] == split]
        yy = s["option"].map(y) + dy
        ax.hlines(yy, s["ic_bas"], s["ic_haut"], color=style.COULEUR_SPLIT[split], linewidth=1.5, alpha=0.45)
        ax.scatter(s["bal_acc"], yy, s=30, color=style.COULEUR_SPLIT[split], label=nom, zorder=3, edgecolor=style.SURFACE, linewidth=0.8)
    hasard = d.groupby("split")["hasard"].median()
    for split in hasard.index:
        ax.axvline(hasard[split], color=style.COULEUR_SPLIT[split], linewidth=1, linestyle=(0, (2, 3)))
    ax.text(hasard.max(), len(ordre) - 0.3, " hasard", color=style.ENCRE2, fontsize=8, va="bottom")
    ax.set_yticks(range(len(ordre)), ordre, fontsize=7.5)
    ax.set_ylim(-0.7, len(ordre) + 0.4)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("balanced accuracy par coquillage (trait : intervalle à 95 %, bootstrap)")
    ax.grid(axis="y", visible=False)
    ax.set_title(titre or f"Toutes les options testées — niveau {niveau}", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8, borderaxespad=0.2)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=150, bbox_inches="tight")  # garde les noms d'options entiers, quelle que soit leur longueur
    plt.close(fig)


def confusion(preds: pd.DataFrame, sortie: Path, titre: str) -> None:
    """Matrice de confusion par coquillage (effectifs), une seule teinte du clair au foncé."""
    plt = style.appliquer()
    from matplotlib.colors import LinearSegmentedColormap

    p = preds[preds["evalue"]]
    vrais = sorted(p["vrai"].unique())
    predits = vrais + sorted(set(p["predit"]) - set(vrais))
    M = pd.crosstab(p["vrai"], p["predit"]).reindex(index=vrais, columns=predits, fill_value=0)
    cmap = LinearSegmentedColormap.from_list("bleu", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(1.3 * len(predits) + 2.2, 1.0 * len(vrais) + 1.8))
    ax.imshow(M.to_numpy(), cmap=cmap, vmin=0, vmax=max(1, M.to_numpy().max()))
    for i in range(len(vrais)):
        for j in range(len(predits)):
            v = M.iat[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                        color="#ffffff" if v > 0.5 * M.to_numpy().max() else style.ENCRE)
    ax.set_xticks(range(len(predits)), predits)
    ax.set_yticks(range(len(vrais)), vrais)
    ax.set_xlabel("prédit")
    ax.set_ylabel("vrai")
    ax.grid(False)
    ax.set_title(titre, fontsize=10.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=150)
    plt.close(fig)


def robustesse_zones(res: pd.DataFrame, sortie: Path) -> None:
    """Question 6 : score par lot quand on ne garde que k zones par coquillage (3 tirages), face à la référence."""
    plt = style.appliquer()
    z = res[res["note"].str.contains("ROBUSTESSE") & (res["split"] == "lot")].copy()
    if z.empty:
        return
    z["k"] = z["features"].str.extract(r"-k([0-9]+)-t")[0].astype(int)
    z["tirage"] = z["features"].str.extract(r"-t([0-9]+)$")[0].astype(int)
    ref = res[(res["features"] == "dinov2reg-b tile224-r1-n16-mid-meanpatch xtous") & (res["classifieur"] == "logreg C=1")
              & (res["split"] == "lot") & ~res["note"].str.contains("une ligne par coquillage|SONDE")]
    ks = sorted(z["k"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, niveau in zip(axes, ("classe", "ordre")):
        d = z[z["niveau"] == niveau]
        x = d["k"].map({k: i for i, k in enumerate(ks)}) + (d["tirage"] - 1) * 0.16
        ax.vlines(x, d["ic_bas"], d["ic_haut"], color=style.SERIE[0], linewidth=1.5, alpha=0.45)
        ax.scatter(x, d["bal_acc"], s=34, color=style.SERIE[0], zorder=3, edgecolor=style.SURFACE, linewidth=0.8,
                   label="k zones tirées au hasard (3 tirages)")
        r = ref[ref["niveau"] == niveau]
        if len(r):
            r = r.iloc[-1]
            ax.vlines(len(ks), r["ic_bas"], r["ic_haut"], color=style.SERIE[1], linewidth=1.5, alpha=0.45)
            ax.scatter([len(ks)], [r["bal_acc"]], s=44, color=style.SERIE[1], zorder=3, edgecolor=style.SURFACE, linewidth=0.8,
                       label="toutes les zones, 5 à 36 selon le coquillage (R54, R56)")
            ax.axhline(r["hasard"], color=style.ENCRE2, linewidth=1, linestyle=(0, (2, 3)))
            ax.text(-0.45, r["hasard"] + 0.015, "hasard", fontsize=8, color=style.ENCRE2)
        ax.set_xticks(range(len(ks) + 1), [str(k) for k in ks] + ["toutes"])
        ax.set_xlabel("zones par coquillage (une zone = 3 images, une par grossissement)")
        ax.set_title(f"{niveau}, par lot")
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("balanced accuracy (trait : intervalle à 95 %)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Combien de zones faut-il photographier ? (référence réentraînée et testée avec k zones par coquillage)", x=0.01,
                 ha="left", fontsize=11.5, weight="bold")
    fig.tight_layout()
    fig.savefig(sortie, dpi=150)
    plt.close(fig)


def courbe_apprentissage(res: pd.DataFrame, sortie: Path) -> None:
    """Question 6 : score par lot quand l'entraînement ne garde que 25, 50 ou 75 % des lots (3 tirages), face à la référence."""
    plt = style.appliquer()
    z = res[res["note"].str.contains("APPRENTISSAGE") & (res["split"] == "lot")].copy()
    if z.empty:
        return
    z["part"] = z["features"].str.extract(r"-lots([0-9]+)-t")[0].astype(int)
    z["tirage"] = z["features"].str.extract(r"-t([0-9]+)$")[0].astype(int)
    ref = res[(res["features"] == "dinov2reg-b tile224-r1-n16-mid-meanpatch xtous") & (res["classifieur"] == "logreg C=1")
              & (res["split"] == "lot") & ~res["note"].str.contains("une ligne par coquillage|SONDE")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, niveau in zip(axes, ("classe", "ordre")):
        d = z[z["niveau"] == niveau]
        x = d["part"] + (d["tirage"] - 1) * 2.2
        ax.vlines(x, d["ic_bas"], d["ic_haut"], color=style.SERIE[0], linewidth=1.5, alpha=0.45)
        ax.scatter(x, d["bal_acc"], s=34, color=style.SERIE[0], zorder=3, edgecolor=style.SURFACE, linewidth=0.8,
                   label="une part des lots, tirée au hasard (3 tirages)")
        moy = d.groupby("part")["bal_acc"].mean()
        r = ref[ref["niveau"] == niveau]
        if len(r):
            r = r.iloc[-1]
            ax.vlines(100, r["ic_bas"], r["ic_haut"], color=style.SERIE[1], linewidth=1.5, alpha=0.45)
            ax.scatter([100], [r["bal_acc"]], s=44, color=style.SERIE[1], zorder=3, edgecolor=style.SURFACE, linewidth=0.8,
                       label="tous les lots (R54, R56)")
            moy.loc[100] = r["bal_acc"]
            ax.axhline(r["hasard"], color=style.ENCRE2, linewidth=1, linestyle=(0, (2, 3)))
            ax.text(14, r["hasard"] + 0.015, "hasard", fontsize=8, color=style.ENCRE2)
        ax.plot(moy.index, moy.to_numpy(), color=style.ENCRE2, linewidth=1.2, zorder=2, label="moyenne des tirages")
        ax.set_xticks([25, 50, 75, 100], ["25 %" + chr(10) + "(3 lots)", "50 %" + chr(10) + "(6 lots)", "75 %" + chr(10) + "(9 lots)", "100 %" + chr(10) + "(12 lots)"])
        ax.set_xlim(12, 108)
        ax.set_xlabel("part des lots d'entraînement gardée dans chaque pli")
        ax.set_title(f"{niveau}, par lot")
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("balanced accuracy (trait : intervalle à 95 %)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Plus de lots aideraient-ils ? (référence entraînée sur une part des lots, test inchangé)", x=0.01, ha="left",
                 fontsize=11.5, weight="bold")
    fig.tight_layout()
    fig.savefig(sortie, dpi=150)
    plt.close(fig)


def main() -> None:
    depot = Path(".")
    res = lire_results(depot)
    fig = depot / "reports" / "figures"
    for niveau in ("classe", "ordre"):
        carte_options(res, niveau, fig / f"carte_options_{niveau}.png")
    robustesse_zones(res, fig / "robustesse_zones.png")
    courbe_apprentissage(res, fig / "courbe_apprentissage.png")
    res.to_csv(depot / "reports" / "results.csv", index=False)
    for rid, nom in (("R40", "ordre_lot_meanpatch_concat"), ("R38", "classe_lot_meanpatch_concat")):
        f = depot / "reports" / "preds" / f"{rid}.csv"
        if f.exists():
            r = res[res["id"] == rid].iloc[0]
            confusion(pd.read_csv(f), fig / f"confusion_{rid}_{nom}.png",
                      f"{rid} · {r.niveau}, un lot laissé de côté · {r.n_ind} coquillages · bal. acc. {r.bal_acc:.2f}")
    print(f"{len(res)} lignes de RESULTS, figures dans {fig}")


if __name__ == "__main__":
    main()
