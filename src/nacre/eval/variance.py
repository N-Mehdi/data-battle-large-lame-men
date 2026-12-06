"""D'où vient la variance de la description ? Exploration sur le jeu étiqueté seulement : aucun score, rien n'est appris.

    PYTHONPATH=src python -m nacre.eval.variance --racine <dataset_etudiants> --cache <cache>

Chaque tuile est décrite par 768 nombres (description de référence, centrée et réduite). On découpe la variance totale en étages
emboîtés : classe > ordre > lot > coquillage > image > tuile. La part d'un étage est ce que gagne la somme des carrés entre groupes
quand on passe du découpage du dessus à celui-ci. Pour les étages classe, ordre et lot, on donne aussi la part attendue au hasard
(les ordres répartis au hasard entre les classes, les lots entre les ordres de leur classe, les coquillages entre les lots de leur
ordre) : les groupes sont petits, une part non nulle apparaît même sans effet.

Sorties : reports/explo/variance.csv et reports/explo/similarite_grossissements.csv (ressemblance de chaque paire de coquillages
vue à chaque grossissement : cosinus des descriptions moyennes centrées-réduites, comme reports/explo/similarite.csv).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ETAGES = ["classe", "ordre", "lot", "coquillage", "image", "tuile"]
CLES = {"classe": ["classe"], "ordre": ["classe", "ordre"], "lot": ["classe", "ordre", "lot"],
        "coquillage": ["classe", "ordre", "lot", "id_ind"], "image": ["classe", "ordre", "lot", "id_ind", "nom_image"]}


def _entre(M: np.ndarray, n: np.ndarray, groupes: np.ndarray) -> float:
    """Somme des carrés entre groupes, à partir de moyennes M (une ligne par unité) pondérées par n ; la moyenne générale est 0."""
    g = pd.DataFrame(M * n[:, None]).groupby(groupes, sort=False).sum().to_numpy()
    ng = pd.Series(n).groupby(groupes, sort=False).sum().to_numpy()
    return float(((g ** 2).sum(1) / ng).sum())


def _code(meta: pd.DataFrame, cles: list[str]) -> np.ndarray:
    return meta[cles].astype(str).agg("|".join, axis=1).to_numpy()


def decomposer(meta: pd.DataFrame, X: np.ndarray, n_perm: int = 500, graine: int = 0) -> dict:
    """Parts de variance par étage (somme 1) ; pour classe, ordre et lot : part attendue au hasard (moyenne, 97,5e centile)
    et rang (proportion des tirages au hasard qui font au moins autant)."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    total = float((Z ** 2).sum())
    un = np.ones(len(Z))
    cumul = [_entre(Z, un, _code(meta, CLES[e])) for e in ETAGES[:-1]] + [total]
    parts = np.diff([0.0] + cumul) / total
    # Hasard, étage par étage, sur les moyennes par coquillage : les unités de l'étage du dessous changent de groupe.
    cq = meta.groupby("id_ind", sort=False).agg(classe=("classe", "first"), ordre=("ordre", "first"), lot=("lot", "first")).reset_index()
    idx = pd.Series(np.arange(len(cq)), index=cq.id_ind)[meta.id_ind].to_numpy()
    n = np.bincount(idx, minlength=len(cq)).astype(float)
    M = pd.DataFrame(Z).groupby(idx).mean().to_numpy()
    cq["unite"] = _code(cq, CLES["lot"])  # un lot à l'intérieur d'un ordre
    rng = np.random.default_rng(graine)
    s_classe, s_ordre = cumul[0], cumul[1]
    hasard = {"classe": [], "ordre": [], "lot": []}
    for _ in range(n_perm):
        # classe : les ordres sont répartis au hasard entre les classes (même nombre d'ordres par classe)
        o = cq.drop_duplicates("ordre")
        c = cq.ordre.map(dict(zip(o.ordre, rng.permutation(o.classe.to_numpy())))).to_numpy()
        hasard["classe"].append(_entre(M, n, c) / total)
        # ordre : les lots sont répartis au hasard entre les ordres de leur classe
        u = cq.drop_duplicates("unite")
        perm = u.ordre.to_numpy().copy()
        for k in u.groupby("classe").indices.values():
            perm[k] = rng.permutation(perm[k])
        o2 = cq.unite.map(dict(zip(u.unite, perm))).to_numpy()
        hasard["ordre"].append((_entre(M, n, _code(cq.assign(ordre=o2), CLES["ordre"])) - s_classe) / total)
        # lot : les coquillages changent de lot à l'intérieur de leur ordre (tailles de lots conservées)
        lot = cq.lot.to_numpy().copy()
        for k in cq.groupby(["classe", "ordre"]).indices.values():
            lot[k] = rng.permutation(lot[k])
        hasard["lot"].append((_entre(M, n, _code(cq.assign(lot=lot), CLES["lot"])) - s_ordre) / total)
    r = dict(zip(ETAGES, parts))
    for i, e in enumerate(("classe", "ordre", "lot")):
        h = np.array(hasard[e])
        r |= {f"{e}_hasard": float(h.mean()), f"{e}_hasard_haut": float(np.percentile(h, 97.5)), f"{e}_rang": float(np.mean(h >= parts[i] - 1e-12))}
    return r


def ressemblance(meta: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
    """Cosinus entre descriptions moyennes centrées-réduites des coquillages (une matrice carrée)."""
    M = pd.DataFrame(X).groupby(meta.id_ind.to_numpy(), sort=True).mean()
    Z = (M - M.mean(0)) / (M.std(0, ddof=0) + 1e-9)
    Z = Z.div(np.linalg.norm(Z, axis=1), axis=0)
    return Z @ Z.T


def main() -> None:
    from nacre.data import charger_tableau, table_individus
    from nacre.eval.exploration import REF, _lire

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    a = p.parse_args()
    ind = table_individus(charger_tableau(a.racine))
    ind["id_ind"] = ind["id_ind"].astype(str)
    meta, X = _lire(a.cache, *REF, "etudiants")
    meta = meta.merge(ind[["id_ind", "lot", "classe", "ordre"]], on="id_ind", how="left")
    ok = (meta.classe.notna() & meta.ordre.notna()).to_numpy()
    meta, X = meta[ok].reset_index(drop=True), X[ok].astype(np.float64)
    lignes, sims = [], {}
    for g in ["200x200", "200x500", "200x1500", "tous"]:
        k = np.ones(len(meta), bool) if g == "tous" else (meta.grossissement == g).to_numpy()
        m = meta[k].reset_index(drop=True)
        d = decomposer(m, X[k])
        lignes.append({"grossissement": g, "n_tuiles": int(k.sum()), "n_images": m.nom_image.nunique(), "n_coquillages": m.id_ind.nunique()} | {c: round(v, 4) for c, v in d.items()})
        print(lignes[-1], flush=True)
        if g != "tous":
            sims[g] = ressemblance(m, X[k])
    sortie = Path("reports") / "explo"
    pd.DataFrame(lignes).to_csv(sortie / "variance.csv", index=False, lineterminator="\n")
    ids = list(sims["200x200"].index)
    paires = [dict(a=ids[i], b=ids[j]) | {f"s{g.split('x')[1]}": round(float(s.loc[ids[i], ids[j]]), 4) for g, s in sims.items()}
              for i in range(len(ids)) for j in range(i + 1, len(ids))]
    pd.DataFrame(paires).to_csv(sortie / "similarite_grossissements.csv", index=False, lineterminator="\n")
    print(f"VARIANCE_OK {len(lignes)} lignes, {len(paires)} paires", flush=True)


if __name__ == "__main__":
    main()
