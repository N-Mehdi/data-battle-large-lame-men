"""T02 : juge commun. Tout score annoncé passe par `evaluer` puis `consigner`.

Principes (CLAUDE.md, skill evaluer-et-logger) :
- l'unité évaluée est le coquillage `id_ind`, jamais l'image : les probabilités des lignes d'un même
  coquillage (tuiles, images, zones) sont moyennées avant le score ;
- deux découpages : `ind` (un coquillage laissé de côté à tour de rôle) et `lot` (un lot entier laissé
  de côté : le jeu de test du jury contient des lots jamais vus) ;
- balanced accuracy + F1 macro au niveau coquillage, IC95 par bootstrap sur les coquillages ;
- découpages déterministes : deux lignes de RESULTS se comparent coquillage par coquillage.
`split="image"` existe seulement pour la démonstration de fuite (T08) : découpage et score par ligne.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

INCONNU = "Inconnu"
JOURS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]


def classifieur_defaut():
    """Témoin : standardisation + régression logistique L2 (C=1), classes équilibrées. Aucun réglage sur le test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))


def etiquettes(individus: pd.DataFrame, niveau: str, min_ind: int = 3) -> tuple[pd.Series, dict]:
    """Label de chaque coquillage au niveau demandé.

    Écartés (ni entraînement ni test) : coquillages « Inconnu » à ce niveau et taxons de moins de
    `min_ind` coquillages (DECISIONS : seuil d'évaluation ≥ 3 individus). Renvoie (labels, écartés).
    """
    lab = individus.set_index("id_ind")[niveau].astype(str)
    inconnus = lab[lab == INCONNU].index.tolist()
    lab = lab[lab != INCONNU]
    tailles = lab.value_counts()
    rares = tailles[tailles < min_ind].to_dict()
    lab = lab[lab.map(tailles) >= min_ind]
    return lab, {"inconnus": inconnus, "taxons_rares": rares}


def _recalls(vrai: np.ndarray, predit: np.ndarray, classes: list[str]) -> np.ndarray:
    return np.array([(predit[vrai == c] == c).mean() if (vrai == c).any() else np.nan for c in classes])


def bal_acc(vrai, predit, classes) -> float:
    """Moyenne des rappels sur les classes évaluées présentes."""
    return float(np.nanmean(_recalls(np.asarray(vrai), np.asarray(predit), list(classes))))


def f1_macro(vrai, predit, classes) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(vrai, predit, labels=list(classes), average="macro", zero_division=0))


def bootstrap_ic(vrai, predit, classes, n_boot: int = 1000, graine: int = 0) -> tuple[float, float]:
    """IC95 de la balanced accuracy par rééchantillonnage des coquillages (percentiles)."""
    vrai, predit = np.asarray(vrai), np.asarray(predit)
    rng = np.random.default_rng(graine)
    n = len(vrai)
    scores = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        scores.append(bal_acc(vrai[i], predit[i], classes))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


@dataclass
class Resultat:
    niveau: str
    split: str
    classes: list[str]
    classes_evaluees: list[str]
    n_ind: int
    bal_acc: float
    ic: tuple[float, float]
    f1_macro: float
    hasard: float  # balanced accuracy d'un classifieur majoritaire = 1 / nombre de classes évaluées
    preds: pd.DataFrame  # id_ind, lot, niveau, vrai, predit, proba_max, evalue (+ p_<classe>)
    ecartes: dict = field(default_factory=dict)
    remarques: list[str] = field(default_factory=list)

    def resume(self) -> str:
        return (f"{self.niveau}/{self.split} n={self.n_ind} bal_acc={self.bal_acc:.2f} "
                f"[{self.ic[0]:.2f}–{self.ic[1]:.2f}] F1={self.f1_macro:.2f} (hasard {self.hasard:.2f})")


def _ajuster_predire(fabrique, X_tr, y_tr, X_te, classes):
    """Probabilités (n_test, n_classes) alignées sur `classes` ; classes absentes du train -> 0."""
    presentes = np.unique(y_tr)
    P = np.zeros((len(X_te), len(classes)), dtype=np.float64)
    if len(presentes) == 1:
        P[:, classes.index(presentes[0])] = 1.0
        return P
    clf = fabrique()
    clf.fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)
    for j, c in enumerate(clf.classes_):
        P[:, classes.index(c)] = p[:, j]
    return P


def evaluer(
    meta: pd.DataFrame,
    X: np.ndarray,
    individus: pd.DataFrame,
    niveau: str,
    split: str = "ind",
    classifieur=classifieur_defaut,
    min_ind: int = 3,
    n_boot: int = 1000,
    graine: int = 0,
    n_jobs: int = 1,
    part_train: float = 1.0,
    graine_train: int = 0,
) -> Resultat:
    """Évalue des features par validation croisée groupée et renvoie les prédictions par coquillage.

    meta : une ligne par ligne de X, colonne `id_ind` obligatoire (tuile, image, zone ou coquillage).
    individus : une ligne par coquillage (`nacre.data.table_individus`) : id_ind, lot, niveaux.
    classifieur : fonction sans argument qui renvoie un estimateur sklearn avec predict_proba.
    split : "ind" (un coquillage dehors), "lot" (un lot dehors), "image" (démo de fuite, score par ligne).
    Avec split="lot", un taxon présent dans un seul lot ne peut pas être prédit quand son lot est
    dehors : il reste dans l'entraînement des autres folds mais n'est pas compté dans le score.
    part_train < 1 (courbe d'apprentissage) : dans chaque pli, l'entraînement ne garde qu'une part des lots
    disponibles, tirés au hasard (graine_train) ; le test ne change pas.
    """
    from joblib import Parallel, delayed

    X = np.asarray(X)
    assert len(meta) == len(X), "meta et X doivent avoir le même nombre de lignes"
    lab, ecartes = etiquettes(individus, niveau, min_ind)
    garder = meta["id_ind"].astype(str).isin(lab.index).to_numpy()
    ids = meta["id_ind"].astype(str).to_numpy()[garder]
    X = X[garder]
    y = lab.reindex(ids).to_numpy()
    lot_de = individus.set_index("id_ind")["lot"]
    lots = lot_de.reindex(ids).to_numpy()
    classes = sorted(lab.unique())
    remarques = []
    if len(classes) < 2:
        raise ValueError(f"Niveau {niveau} : moins de 2 taxons avec ≥ {min_ind} coquillages")

    if split == "ind":
        groupes = ids
    elif split == "lot":
        groupes = lots
    elif split == "image":
        from sklearn.model_selection import StratifiedKFold

        plis = list(StratifiedKFold(5, shuffle=True, random_state=graine).split(X, y))
    else:
        raise ValueError(f"split inconnu : {split}")
    if split in ("ind", "lot"):
        plis = [(np.flatnonzero(groupes != g), np.flatnonzero(groupes == g)) for g in pd.unique(groupes)]
        for tr, te in plis:  # contrôle de fuite
            assert not set(ids[tr]) & set(ids[te]), "fuite : un coquillage en train et en test"

    if part_train < 1.0 and split in ("ind", "lot"):
        rng = np.random.default_rng(graine_train)
        reduits = []
        for tr, te in plis:
            dispo = pd.unique(lots[tr])
            k = max(2, int(round(part_train * len(dispo))))
            for _ in range(50):  # on retire jusqu'à avoir au moins deux taxons à apprendre
                garde = rng.choice(dispo, size=min(k, len(dispo)), replace=False)
                sous = tr[np.isin(lots[tr], garde)]
                if len(np.unique(y[sous])) >= 2:
                    break
            reduits.append((sous, te))
        plis = reduits
        remarques.append(f"entraînement réduit à {part_train:.0%} des lots de chaque pli (tirage {graine_train})")

    probas = Parallel(n_jobs=n_jobs)(
        delayed(_ajuster_predire)(classifieur, X[tr], y[tr], X[te], classes) for tr, te in plis
    )
    P = np.zeros((len(X), len(classes)))
    for (_, te), p in zip(plis, probas):
        P[te] = p

    if split == "image":  # une « unité » = une ligne : c'est précisément l'erreur à montrer
        unite = pd.DataFrame(P, columns=classes)
        unite.insert(0, "id_ind", ids)
        vrai = y
    else:
        unite = pd.DataFrame(P, columns=classes).groupby(ids, sort=False).mean()
        unite.index.name = "id_ind"
        unite = unite.reset_index()
        vrai = lab.reindex(unite["id_ind"]).to_numpy()
    Pm = unite[classes].to_numpy()
    predit = np.array(classes)[Pm.argmax(axis=1)]

    classes_evaluees = classes
    if split == "lot":
        n_lots = pd.Series(lot_de.reindex(lab.index).to_numpy(), index=lab.to_numpy()).groupby(level=0).nunique()
        classes_evaluees = [c for c in classes if n_lots[c] >= 2]
        mono = [c for c in classes if n_lots[c] < 2]
        if mono:
            remarques.append("taxons d'un seul lot, non comptés : " + ", ".join(mono))
        if len(classes_evaluees) < 2:
            raise ValueError(f"Niveau {niveau} : moins de 2 taxons présents dans ≥ 2 lots")
    evalue = np.isin(vrai, classes_evaluees)

    preds = pd.DataFrame({
        "id_ind": unite["id_ind"].to_numpy(),
        "lot": lot_de.reindex(unite["id_ind"]).to_numpy(),
        "niveau": niveau,
        "vrai": vrai,
        "predit": predit,
        "proba_max": Pm.max(axis=1).round(4),
        "evalue": evalue,
    })
    for j, c in enumerate(classes):
        preds[f"p_{c}"] = Pm[:, j].round(4)
    v, p = vrai[evalue], predit[evalue]
    ic = bootstrap_ic(v, p, classes_evaluees, n_boot, graine) if n_boot else (float("nan"), float("nan"))
    return Resultat(
        niveau=niveau, split=split, classes=classes, classes_evaluees=classes_evaluees,
        n_ind=int(evalue.sum()), bal_acc=bal_acc(v, p, classes_evaluees), ic=ic,
        f1_macro=f1_macro(v, p, classes_evaluees), hasard=1.0 / len(classes_evaluees),
        preds=preds, ecartes=ecartes, remarques=remarques,
    )


def permutation_labels(meta, X, individus, niveau, split="ind", n_perm: int = 200, graine: int = 0, **kw) -> dict:
    """Permute les labels entre coquillages (les images d'un coquillage gardent le même label) et réévalue.

    Renvoie le score observé, la moyenne sous permutation et la p-valeur (n_pires + 1) / (n_perm + 1).
    """
    obs = evaluer(meta, X, individus, niveau, split, n_boot=0, **kw).bal_acc
    rng = np.random.default_rng(graine)
    lab, _ = etiquettes(individus, niveau, kw.get("min_ind", 3))
    sous = individus[individus["id_ind"].isin(lab.index)].copy()
    scores = []
    for _ in range(n_perm):
        perm = sous.copy()
        perm[niveau] = rng.permutation(perm[niveau].to_numpy())
        scores.append(evaluer(meta, X, perm, niveau, split, n_boot=0, **kw).bal_acc)
    scores = np.array(scores)
    return {"observe": obs, "moyenne_permutation": float(scores.mean()),
            "p": float(((scores >= obs).sum() + 1) / (n_perm + 1)), "n_perm": n_perm}


def comparer(preds_a: pd.DataFrame, preds_b: pd.DataFrame, n_boot: int = 1000, graine: int = 0) -> dict:
    """T13 : différence de balanced accuracy B − A sur les mêmes coquillages, IC95 par bootstrap apparié."""
    a = preds_a[preds_a["evalue"]].set_index("id_ind")
    b = preds_b[preds_b["evalue"]].set_index("id_ind").reindex(a.index)
    if b["vrai"].isna().any() or (a["vrai"] != b["vrai"]).any():
        raise ValueError("Les deux résultats ne portent pas sur les mêmes coquillages et labels")
    classes = sorted(a["vrai"].unique())
    v, pa, pb = a["vrai"].to_numpy(), a["predit"].to_numpy(), b["predit"].to_numpy()
    rng = np.random.default_rng(graine)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(v), len(v))
        diffs.append(bal_acc(v[i], pb[i], classes) - bal_acc(v[i], pa[i], classes))
    return {"difference": bal_acc(v, pb, classes) - bal_acc(v, pa, classes),
            "ic": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))), "n_ind": len(v)}


def _commit(depot: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=depot).strip()
    except Exception:
        return "inconnu"


def _quand() -> str:
    try:
        from zoneinfo import ZoneInfo

        t = datetime.now(ZoneInfo("Europe/Paris"))
    except Exception:
        t = datetime.now()
    return f"{JOURS[t.weekday()]} {t.hour}h"


def consigner(
    res: Resultat,
    role: str,
    modalite: str,
    features: str,
    classifieur: str = "logreg C=1",
    note: str = "",
    depot: str | Path = ".",
) -> str:
    """Ajoute la ligne à memory/RESULTS.md et écrit reports/preds/R##.csv. Renvoie l'identifiant R##."""
    depot = Path(depot)
    fichier = depot / "memory" / "RESULTS.md"
    texte = fichier.read_text(encoding="utf-8")
    numeros = [int(l.split("|")[1].strip()[1:]) for l in texte.splitlines()
               if l.startswith("| R") and l.split("|")[1].strip()[1:].isdigit()]
    rid = f"R{(max(numeros) + 1 if numeros else 1):02d}"
    notes = [note] if note else []
    notes.append(f"hasard {res.hasard:.2f}")
    if len(res.classes_evaluees) != len(res.classes) or res.ecartes.get("taxons_rares"):
        notes.append("classes : " + ", ".join(res.classes_evaluees))
    notes += res.remarques
    ic = "" if np.isnan(res.ic[0]) else f" [{res.ic[0]:.2f}–{res.ic[1]:.2f}]"
    ligne = (f"| {rid} | {_quand()} | {role} | {modalite} | {features} | {classifieur} | {res.niveau} | {res.split} | "
             f"{res.n_ind} | {res.bal_acc:.2f}{ic} | {res.f1_macro:.2f} | {_commit(depot)} | {' ; '.join(notes)} |")
    fichier.write_text(texte.rstrip("\n") + "\n" + ligne + "\n", encoding="utf-8")
    dossier = depot / "reports" / "preds"
    dossier.mkdir(parents=True, exist_ok=True)
    res.preds.to_csv(dossier / f"{rid}.csv", index=False)
    return rid
