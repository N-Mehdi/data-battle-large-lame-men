"""Deux améliorations testées sans jamais regarder le lot évalué, toutes consignées par le juge commun.

    PYTHONPATH=src python -m nacre.micro.selection --racine <...>/dataset_etudiants --cache ~/work/cache --consigner

1. Choix du grossissement par validation imbriquée (question 2 du sujet). Dans chaque pli du juge, le classifieur
   compare lui-même, sur ses seuls lots d'entraînement et par lot laissé de côté, quatre options : les trois
   grossissements ensemble, ou un seul (x200, x500, x1500). Il garde la meilleure (balanced accuracy interne, puis
   probabilité moyenne donnée au bon taxon ; les trois ensemble en cas d'égalité parfaite),
   puis prédit le lot tenu à l'écart. Le score du juge n'a donc servi à aucun choix.
2. Modèle descendant : P(ordre) = P(classe) x P(ordre | classe). L'ordre est cherché parmi les ordres de la
   classe prédite ; un coquillage ne peut plus recevoir un ordre d'une autre classe avec une forte probabilité.

Pour que ces classifieurs passent par `evaluer` (qui ne transmet que X et y), trois colonnes sont ajoutées à la
fin de X : code du grossissement, du lot, du coquillage (`avec_aux`). Elles ne servent jamais de descripteurs.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from nacre.data import INCONNU, NIVEAUX, charger_tableau, table_individus
from nacre.eval import classifieur_defaut, consigner, evaluer

from .baseline import GROSSISSEMENTS
from .experiences import charger_spec

N_AUX = 3
OPTIONS = ("tous", (0,), (1,), (2,))  # indices de GROSSISSEMENTS
OPTIONS_PAIRES = OPTIONS + ((0, 1),)  # + les deux faibles grossissements ensemble


def nom_option(o) -> str:
    return "tous" if o == "tous" else "+".join(GROSSISSEMENTS[i] for i in o)


def _masque(g, o):
    return np.ones(len(g), bool) if o == "tous" else np.isin(g, o)


def avec_aux(meta: pd.DataFrame, X: np.ndarray, lot_de: dict) -> np.ndarray:
    """X suivi de trois colonnes : code du grossissement, lot, code du coquillage."""
    ids = meta["id_ind"].astype(str)
    g = meta["grossissement"].map({g: i for i, g in enumerate(GROSSISSEMENTS)}).to_numpy(np.float32)
    lot = ids.map(lot_de).fillna(-1).to_numpy(np.float32)
    coq = pd.factorize(ids)[0].astype(np.float32)
    return np.concatenate([np.asarray(X, np.float32), g[:, None], lot[:, None], coq[:, None]], axis=1)


def _decoupe(X):
    X = np.asarray(X)
    return X[:, :-N_AUX], X[:, -3].astype(int), X[:, -2].astype(int), X[:, -1].astype(int)


class SansAux(BaseEstimator, ClassifierMixin):
    """Classifieur ordinaire sur les descripteurs, colonnes auxiliaires retirées."""

    def __init__(self, fabrique=classifieur_defaut):
        self.fabrique = fabrique

    def fit(self, X, y):
        self.modele_ = self.fabrique().fit(_decoupe(X)[0], y)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(_decoupe(X)[0])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def score_interne(F, y, lots, coq, fabrique) -> tuple[float, float] | None:
    """Par lot laissé de côté, sur les seules lignes reçues : (balanced accuracy, probabilité moyenne du bon taxon)."""
    ids = coq.astype(str)
    ind = pd.DataFrame({"id_ind": ids, "lot": lots, "y": y}).drop_duplicates("id_ind")
    try:
        res = evaluer(pd.DataFrame({"id_ind": ids}), F, ind, "y", "lot", classifieur=fabrique, min_ind=1, n_boot=0)
    except ValueError:
        return None
    e = res.preds[res.preds["evalue"]]
    p_vrai = np.array([r[f"p_{r['vrai']}"] for _, r in e.iterrows()])
    return res.bal_acc, float(pd.Series(p_vrai).groupby(e["vrai"].to_numpy()).mean().mean())


class ChoixGrossissement(BaseEstimator, ClassifierMixin):
    """Choisit le(s) grossissement(s) par validation croisée interne par lot, puis s'entraîne sur ce choix."""

    def __init__(self, fabrique=classifieur_defaut, options=OPTIONS, journal=None, etiquette="", critere="exactitude"):
        self.fabrique, self.options, self.journal, self.etiquette = fabrique, options, journal, etiquette
        self.critere = critere  # « exactitude » (puis probabilité) ou « proba » (probabilité du bon taxon, puis exactitude)

    def fit(self, X, y):
        F, g, lots, coq = _decoupe(X)
        y = np.asarray(y)
        self.scores_, self.choix_, meilleur = {}, self.options[0], None
        for o in self.options:
            m = _masque(g, o)
            s = score_interne(F[m], y[m], lots[m], coq[m], self.fabrique) if m.any() else None
            self.scores_[nom_option(o)] = None if s is None else [round(v, 4) for v in s]
            cle = None if s is None else (s if self.critere == "exactitude" else s[::-1])
            if cle is not None and (meilleur is None or cle > meilleur):  # strict : la première option gagne les égalités
                meilleur, self.choix_ = cle, o
        m = _masque(g, self.choix_)
        self.modele_ = self.fabrique().fit(F[m], y[m])
        self.classes_ = self.modele_.classes_
        if self.journal:
            with open(self.journal, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ou": self.etiquette, "n_coquillages": int(len(np.unique(coq))), "lots": sorted(set(lots.tolist())),
                                    "scores": self.scores_, "choix": nom_option(self.choix_)}, ensure_ascii=False) + "\n")
        return self

    def predict_proba(self, X):
        F, g, _, coq = _decoupe(X)
        P = self.modele_.predict_proba(F)
        utile = _masque(g, self.choix_)
        out = np.empty_like(P)
        for c in np.unique(coq):  # chaque ligne reçoit la moyenne des images utiles de son coquillage
            m = coq == c
            out[m] = P[m & utile].mean(axis=0) if (m & utile).any() else P[m].mean(axis=0)
        return out

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class Descendant(BaseEstimator, ClassifierMixin):
    """P(taxon) = P(parent) x P(taxon | parent). `parent_de` : taxon -> taxon parent."""

    def __init__(self, parent_de: dict, fabrique_parent, fabrique_enfant):
        self.parent_de, self.fabrique_parent, self.fabrique_enfant = parent_de, fabrique_parent, fabrique_enfant

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        yp = np.array([self.parent_de[v] for v in y])
        self.classes_ = np.unique(y)
        self.parents_ = np.unique(yp)
        self.parent_ = self.fabrique_parent().fit(X, yp) if len(self.parents_) > 1 else None
        self.enfants_ = {}
        for c in self.parents_:
            m = yp == c
            self.enfants_[c] = self.fabrique_enfant().fit(X[m], y[m]) if len(np.unique(y[m])) > 1 else str(y[m][0])
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        Pp = self.parent_.predict_proba(X) if self.parent_ is not None else np.ones((len(X), 1))
        ordre_parents = list(self.parent_.classes_) if self.parent_ is not None else list(self.parents_)
        out, col = np.zeros((len(X), len(self.classes_))), {c: j for j, c in enumerate(self.classes_)}
        for c, enfant in self.enfants_.items():
            pp = Pp[:, ordre_parents.index(c)]
            if isinstance(enfant, str):
                out[:, col[enfant]] = pp
            else:
                Pe = enfant.predict_proba(X)
                for j, e in enumerate(enfant.classes_):
                    out[:, col[e]] = pp * Pe[:, j]
        return out

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def carte_parents(individus: pd.DataFrame, niveau: str) -> dict:
    parent = NIVEAUX[NIVEAUX.index(niveau) - 1]
    connus = individus[individus[niveau].astype(str) != INCONNU]
    return dict(connus.groupby(niveau)[parent].first())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--spec", default="dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous")
    p.add_argument("--journal", type=Path, default=Path("reports/choix_grossissement.jsonl"))
    p.add_argument("--critere", default="exactitude", choices=["exactitude", "proba"])
    p.add_argument("--paires", action="store_true", help="ajoute l'option x200 + x500")
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--consigner", action="store_true")
    a = p.parse_args()

    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0]
    meta, X = charger_spec(a.cache, a.spec)
    Xa = avec_aux(meta, X, dict(zip(ind["id_ind"].astype(str), ind["lot"])))
    extracteur, variante, _ = a.spec.split(":")
    a.journal.parent.mkdir(parents=True, exist_ok=True)
    a.journal.unlink(missing_ok=True)
    journal = str(a.journal.resolve())

    def choix(ou):
        return partial(ChoixGrossissement, journal=journal, etiquette=ou, critere=a.critere,
                       options=OPTIONS_PAIRES if a.paires else OPTIONS)

    variante_choix = ("" if a.critere == "exactitude" else " (critère : probabilité du bon taxon)") + (" ; option x200+x500" if a.paires else "")

    plan = []  # (niveau, split, mode affiché, texte du classifieur, fabrique)
    for niveau, splits in (("classe", ("lot", "ind")), ("ordre", ("lot", "ind")), ("famille", ("lot",)), ("genre", ("lot",))):
        for split in splits:
            plan.append((niveau, split, "choix-imbriqué", "logreg C=1, grossissement choisi par validation interne par lot" + variante_choix,
                         choix(f"{niveau}/{split}")))
    carte = carte_parents(ind, "ordre")
    for split in ("lot", "ind"):
        plan.append(("ordre", split, "tous", "descendant : P(classe) x P(ordre sachant la classe), logreg C=1",
                     partial(Descendant, carte, SansAux, SansAux)))
        plan.append(("ordre", split, "choix-imbriqué", "descendant, grossissement choisi pour la classe" + variante_choix,
                     partial(Descendant, carte, choix(f"descendant-classe/{split}"), SansAux)))
        plan.append(("ordre", split, "choix-imbriqué", "descendant, grossissement choisi à chaque étage" + variante_choix,
                     partial(Descendant, carte, choix(f"descendant2-classe/{split}"), choix(f"descendant2-ordre/{split}"))))
    if a.critere != "exactitude" or a.paires:  # variantes : pas besoin de refaire le descendant sans choix
        plan = [l for l in plan if "choix" in l[2]]
    for niveau, split, mode, texte, fabrique in plan:
        try:
            res = evaluer(meta, Xa, ind, niveau, split, classifieur=fabrique, n_jobs=a.jobs)
        except ValueError as e:
            print(f"[{niveau} {split} {texte}] non évaluable : {e}", flush=True)
            continue
        rid = consigner(res, "micro", "micro", f"{extracteur} {variante} x{mode}", classifieur=texte,
                        note=f"{len(meta)} lignes") if a.consigner else ""
        print(rid, texte, res.resume(), *res.remarques, flush=True)

    if a.journal.exists():
        j = pd.DataFrame([json.loads(l) for l in a.journal.read_text(encoding="utf-8").splitlines()])
        print(j.groupby(["ou", "choix"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
