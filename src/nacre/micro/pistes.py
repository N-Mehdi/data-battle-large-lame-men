"""Pistes de la nuit du 4 au 5 décembre : ce qui n'avait pas encore été essayé, toujours par le juge commun.

    PYTHONPATH=src python -m nacre.micro.pistes --racine <...>/dataset_etudiants --cache ~/work/cache --exp poids --consigner

--exp :
  poids       chaque coquillage (ou chaque lot) pèse autant à l'entraînement, quel que soit son nombre d'images
  horslot     retrait des k directions qui séparent les lots à l'intérieur d'un même taxon, avant le classifieur
  tuiles      une ligne par tuile au lieu de la moyenne des tuiles par image
  agregation  réunion des images d'un coquillage : moyenne géométrique, médiane, vote (le juge fait la moyenne)
  ascendant   classe (ou ordre) déduits d'un classifieur plus fin : P(classe) = somme des P(ordre) de la classe
  auto        l'extracteur est choisi dans chaque pli par validation interne par lot (aucun regard sur le lot évalué)
  robustesse  entraînement sur les images d'origine, test sur des images perturbées (sombre, clair, teinte, flou)
  augmente    entraînement sur les images d'origine ET leurs copies perturbées, test sur les images d'origine
  durci       comme augmente, mais testé sur les images perturbées (le modèle durci résiste-t-il aux réglages du microscope ?)
  recentrage  chaque lot ramené à sa propre moyenne avant le classifieur (adaptation au lot sans étiquette)
  confondants avant le classifieur, retrait de ce que luminosité, contraste, couleur et netteté de l'image prédisent
  confondants-detail  le même retrait, un groupe de statistiques à la fois (luminosité et contraste, couleur, netteté)
  episodique  apprentissage de métrique par épisodes : prototypes sur des lots, questions sur d'autres lots (5 déc.)
  nettes      seules les k tuiles les plus nettes de chaque image sont gardées (et, en témoin, les k moins nettes)
Les classifieurs reçoivent trois colonnes auxiliaires en fin de X (grossissement, lot, coquillage : `selection.avec_aux`).
Elles ne servent jamais de descripteurs ; celles des lignes de test ne servent qu'à regrouper les images d'un coquillage.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from nacre.data import charger_tableau, table_individus
from nacre.eval import classifieur_defaut, consigner, evaluer

from .experiences import REGLAGE, charger_spec
from .fusion import aligner
from .selection import _decoupe, avec_aux, score_interne

REF = f"dinov2reg-b:{REGLAGE}-mid-meanpatch:tous"
PERTURBATIONS = {"sombre": "luminosité x 0,7", "clair": "luminosité x 1,3", "teinte": "rouge x 1,1 et bleu x 0,9",
                 "flou": "flou gaussien de 1,5 px"}
CANDIDATS = [REF, f"dinov2reg-b:{REGLAGE}-cls:tous", f"dinov2reg-b:{REGLAGE}-meanpatch:tous",
             f"dinov2reg-s:{REGLAGE}-mid-meanpatch:tous", f"dinov2reg-l:{REGLAGE}-mid-meanpatch:tous",
             f"bioclip2:{REGLAGE}-meanpatch:tous", f"texture:{REGLAGE}-fft:tous"]


def _pipeline(C: float = 1.0, class_weight="balanced"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight=class_weight))


class _Base(BaseEstimator, ClassifierMixin):
    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class PoidsEgaux(_Base):
    """Régression logistique où chaque coquillage (ou chaque lot) pèse autant, puis chaque taxon autant."""

    def __init__(self, unite: str = "coquillage", C: float = 1.0):
        self.unite, self.C = unite, C

    def fit(self, X, y):
        F, _, lots, coq = _decoupe(X)
        y = np.asarray(y)
        groupe = coq if self.unite == "coquillage" else lots
        w = 1.0 / pd.Series(groupe).map(pd.Series(groupe).value_counts()).to_numpy(np.float64)
        for c in np.unique(y):  # puis chaque taxon pèse autant (équivalent de class_weight="balanced")
            w[y == c] /= w[y == c].sum()
        w *= len(y) / w.sum()
        self.modele_ = _pipeline(self.C, class_weight=None)
        self.modele_.fit(F, y, logisticregression__sample_weight=w)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(_decoupe(X)[0])


class HorsLot(_Base):
    """Retire les k directions principales des écarts « moyenne d'un lot − moyenne de son taxon », puis logreg.

    Idée : ce qui distingue deux lots d'un même taxon (séance d'acquisition, pièce) n'est pas de la taxonomie.
    Les directions sont estimées sur les seuls lots d'entraînement (projection de nuisance, comme en vérification du locuteur)."""

    def __init__(self, k: int = 3, C: float = 1.0):
        self.k, self.C = k, C

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        F, _, lots, _ = _decoupe(X)
        y = np.asarray(y)
        self.echelle_ = StandardScaler().fit(F)
        Z = self.echelle_.transform(F)
        ecarts = []
        for c in np.unique(y):
            m = y == c
            ls = np.unique(lots[m])
            if len(ls) < 2:
                continue
            centres = np.stack([Z[m & (lots == l)].mean(axis=0) for l in ls])
            ecarts.append(centres - centres.mean(axis=0))
        self.U_ = np.zeros((0, Z.shape[1]))
        if ecarts:
            _, _, vt = np.linalg.svd(np.concatenate(ecarts), full_matrices=False)
            self.U_ = vt[: self.k]
        self.modele_ = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(self._projeter(Z), y)
        self.classes_ = self.modele_.classes_
        return self

    def _projeter(self, Z):
        return Z - (Z @ self.U_.T) @ self.U_

    def predict_proba(self, X):
        return self.modele_.predict_proba(self._projeter(self.echelle_.transform(_decoupe(X)[0])))


class Agregation(_Base):
    """Même classifieur que la référence ; les lignes d'un coquillage reçoivent toutes sa probabilité réunie autrement.

    Le juge moyenne ensuite des lignes identiques : le score est celui de la règle de réunion choisie."""

    def __init__(self, mode: str = "geo", fabrique=classifieur_defaut):
        self.mode, self.fabrique = mode, fabrique

    def fit(self, X, y):
        self.modele_ = self.fabrique().fit(_decoupe(X)[0], y)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        F, _, _, coq = _decoupe(X)
        P = self.modele_.predict_proba(F)
        out = np.empty_like(P)
        for c in np.unique(coq):
            m = coq == c
            if self.mode == "geo":
                a = np.exp(np.log(P[m] + 1e-9).mean(axis=0))
            elif self.mode == "mediane":
                a = np.median(P[m], axis=0)
            elif self.mode == "vote":
                a = np.bincount(P[m].argmax(axis=1), minlength=P.shape[1]).astype(float)
            else:
                raise ValueError(self.mode)
            out[m] = a / a.sum()
        return out


class Ascendant(_Base):
    """Apprend un niveau plus fin (connu pour chaque coquillage d'entraînement) et additionne vers le niveau demandé."""

    def __init__(self, fin_de: dict, fabrique=classifieur_defaut):
        self.fin_de, self.fabrique = fin_de, fabrique  # code du coquillage -> taxon fin

    def fit(self, X, y):
        F, _, _, coq = _decoupe(X)
        y = np.asarray(y)
        yf = np.array([self.fin_de[int(c)] for c in coq])
        self.parent_ = dict(zip(yf, y))
        self.classes_ = np.unique(y)
        self.modele_ = self.fabrique().fit(F, yf) if len(np.unique(yf)) > 1 else None
        return self

    def predict_proba(self, X):
        F = _decoupe(X)[0]
        out = np.zeros((len(F), len(self.classes_)))
        col = {c: j for j, c in enumerate(self.classes_)}
        if self.modele_ is None:
            out[:, 0] = 1.0
            return out
        Pf = self.modele_.predict_proba(F)
        for j, f in enumerate(self.modele_.classes_):
            out[:, col[self.parent_[f]]] += Pf[:, j]
        return out


class Descendant(_Base):
    """Le niveau demandé pondéré par le niveau du dessus : P(ordre) x P(classe de cet ordre), renormalisé, image par image.

    La taxonomie sert de garde-fou : un ordre de gastéropode ne peut pas l'emporter pour une image que le modèle de classe
    lit « bivalve » avec assurance. Les deux modèles sont appris sur les mêmes images d'entraînement (lot évalué à l'écart)."""

    def __init__(self, gros_de: dict, fabrique=classifieur_defaut):
        self.gros_de, self.fabrique = gros_de, fabrique  # code du coquillage -> taxon du niveau au-dessus

    def fit(self, X, y):
        F, _, _, coq = _decoupe(X)
        y = np.asarray(y)
        yg = np.array([self.gros_de[int(c)] for c in coq])
        self.parent_ = dict(zip(y, yg))
        self.fin_ = self.fabrique().fit(F, y)
        self.classes_ = self.fin_.classes_
        self.gros_ = self.fabrique().fit(F, yg) if len(np.unique(yg)) > 1 else None
        return self

    def predict_proba(self, X):
        F = _decoupe(X)[0]
        P = self.fin_.predict_proba(F)
        if self.gros_ is None:
            return P
        Pg = self.gros_.predict_proba(F)
        col = {c: j for j, c in enumerate(self.gros_.classes_)}
        P = P * np.column_stack([Pg[:, col[self.parent_[c]]] for c in self.classes_])
        return P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)


class ChoixBloc(_Base):
    """Choisit une description (un bloc de colonnes) par validation interne par lot, puis s'entraîne dessus.

    Égalité parfaite : la première description (la référence) est gardée. Le lot évalué n'intervient pas."""

    def __init__(self, tailles, noms, fabrique=classifieur_defaut, journal=None, etiquette=""):
        self.tailles, self.noms, self.fabrique, self.journal, self.etiquette = list(tailles), list(noms), fabrique, journal, etiquette

    def _blocs(self, F):
        b = np.cumsum([0] + self.tailles)
        return [F[:, i:j] for i, j in zip(b[:-1], b[1:])]

    def fit(self, X, y):
        F, _, lots, coq = _decoupe(X)
        y = np.asarray(y)
        self.scores_, self.choix_, meilleur = {}, 0, None
        for i, B in enumerate(self._blocs(F)):
            s = score_interne(B, y, lots, coq, self.fabrique)
            self.scores_[self.noms[i]] = None if s is None else [round(v, 4) for v in s]
            if s is not None and (meilleur is None or s > meilleur):
                meilleur, self.choix_ = s, i
        self.modele_ = self.fabrique().fit(self._blocs(F)[self.choix_], y)
        self.classes_ = self.modele_.classes_
        if self.journal:
            with open(self.journal, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ou": self.etiquette, "lots": sorted(set(lots.tolist())), "scores": self.scores_,
                                    "choix": self.noms[self.choix_]}, ensure_ascii=False) + "\n")
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(self._blocs(_decoupe(X)[0])[self.choix_])


class PropreVersPerturbe(_Base):
    """X = [features des images d'origine | features des mêmes images perturbées] : apprend sur les premières, prédit sur les secondes."""

    def __init__(self, d: int, fabrique=classifieur_defaut):
        self.d, self.fabrique = d, fabrique

    def fit(self, X, y):
        self.modele_ = self.fabrique().fit(np.asarray(X)[:, : self.d], y)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(np.asarray(X)[:, self.d :])


class Augmente(_Base):
    """X = [origine | copie 1 | copie 2 | ...], blocs de d colonnes : apprend sur tous les blocs empilés, prédit sur l'origine.

    Idée : si un lot a été photographié plus sombre ou moins net (lot 20), montrer au classifieur les mêmes coquillages
    sous ces réglages doit l'empêcher de prendre le réglage pour de la taxonomie. Aucune image du lot évalué n'est vue."""

    def __init__(self, d: int, fabrique=classifieur_defaut):
        self.d, self.fabrique = d, fabrique

    def fit(self, X, y):
        X = np.asarray(X)
        n = X.shape[1] // self.d
        self.modele_ = self.fabrique().fit(np.concatenate([X[:, k * self.d : (k + 1) * self.d] for k in range(n)]), np.tile(np.asarray(y), n))
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(np.asarray(X)[:, : self.d])


class Durci(_Base):
    """X = [origine | copie 1 | ...], blocs de d colonnes : apprend sur les blocs `appris` empilés, prédit sur le bloc `teste`.

    Suite de `PropreVersPerturbe` : le modèle appris sur les seules images d'origine perd l'ordre quand les images de test
    sont surexposées. Ici il voit aussi, à l'entraînement, des copies modifiées des images des AUTRES lots ; on le teste
    sur les images modifiées du lot tenu à l'écart. Avec `appris` sans le bloc testé, le réglage du test n'a jamais été vu."""

    def __init__(self, d: int, appris: tuple, teste: int, fabrique=classifieur_defaut):
        self.d, self.appris, self.teste, self.fabrique = d, appris, teste, fabrique

    def _bloc(self, X, k):
        return np.asarray(X)[:, k * self.d : (k + 1) * self.d]

    def fit(self, X, y):
        self.modele_ = self.fabrique().fit(np.concatenate([self._bloc(X, k) for k in self.appris]), np.tile(np.asarray(y), len(self.appris)))
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(self._bloc(X, self.teste))


class Recentre(_Base):
    """Soustrait à chaque image la moyenne des images de son lot (lots d'entraînement comme lot évalué), puis logreg.

    C'est l'adaptation au domaine la plus simple, sans étiquette. Elle suppose qu'un lot mêle plusieurs taxons :
    ici 12 lots sur 13 n'en contiennent qu'un, donc la moyenne du lot EST en grande partie le signal cherché."""

    def __init__(self, C: float = 1.0):
        self.C = C

    @staticmethod
    def _centrer(Z, lots):
        Z = Z.copy()
        for l in np.unique(lots):
            Z[lots == l] -= Z[lots == l].mean(axis=0)
        return Z

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        F, _, lots, _ = _decoupe(X)
        self.echelle_ = StandardScaler().fit(F)
        self.modele_ = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(
            self._centrer(self.echelle_.transform(F), lots), y)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        F, _, lots, _ = _decoupe(X)
        return self.modele_.predict_proba(self._centrer(self.echelle_.transform(F), lots))


class SansPriseDeVue(_Base):
    """X = [description (d colonnes) | statistiques de prise de vue de la même image]. Retire de la description ce que
    les statistiques prédisent linéairement (régression ajustée sur l'entraînement seulement), puis logreg.

    La sonde de confondants dit que luminosité, contraste, couleur et netteté suffisent à faire 0,85 à l'ordre par lot.
    Question inverse : que reste-t-il à la description du réseau une fois cette part retirée ? Si le score tient, le
    réseau lit autre chose que la prise de vue ; s'il tombe, on ne peut pas séparer les deux avec ces données."""

    def __init__(self, d: int, carres: bool = False, colonnes=None, fabrique=classifieur_defaut):
        self.d, self.carres, self.colonnes, self.fabrique = d, carres, colonnes, fabrique

    def _brut(self, X):
        S = np.asarray(X, np.float64)[:, self.d :]
        return S if self.colonnes is None else S[:, list(self.colonnes)]

    def _stats(self, X):
        S = (self._brut(X) - self.moy_) / self.ecart_
        if self.carres:
            S = np.concatenate([S, S ** 2], axis=1)
        return np.concatenate([np.ones((len(S), 1)), S], axis=1)

    def _residu(self, X):
        return np.asarray(X, np.float64)[:, : self.d] - self._stats(X) @ self.beta_

    def fit(self, X, y):
        S = self._brut(X)
        self.moy_, self.ecart_ = S.mean(axis=0), S.std(axis=0) + 1e-9
        A = self._stats(X)
        self.beta_ = np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ np.asarray(X, np.float64)[:, : self.d])
        self.modele_ = self.fabrique().fit(self._residu(X), y)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(self._residu(X))


def tuiles_choisies(meta: pd.DataFrame, X: np.ndarray, nettete: np.ndarray, k: int, sens: str = "nettes") -> tuple[pd.DataFrame, np.ndarray]:
    """Une ligne par image : moyenne des k tuiles les plus nettes (ou les moins nettes) de l'image."""
    cles = ["id_ind", "piece", "grossissement", "nom_image"]
    t = meta[cles].assign(nettete=np.asarray(nettete), ligne=np.arange(len(meta)))
    t["rang"] = t.groupby(cles, sort=False)["nettete"].rank(method="first", ascending=(sens != "nettes"))
    t = t[t["rang"] <= k]
    df = pd.DataFrame(np.asarray(X)[t["ligne"].to_numpy()]).assign(**{c: t[c].to_numpy() for c in cles})
    moy = df.groupby(cles, sort=False).mean().reset_index()
    return moy[cles], moy.drop(columns=cles).to_numpy(np.float32)


def tuiles_dispersion(meta: pd.DataFrame, X: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Une ligne par image : moyenne des tuiles (ce que fait la référence) et écart-type entre les tuiles de l'image."""
    cles = ["id_ind", "piece", "grossissement", "nom_image"]
    df = pd.DataFrame(np.asarray(X, dtype=np.float64)).assign(**{c: meta[c].to_numpy() for c in cles})
    g = df.groupby(cles, sort=False)
    moy, ect = g.mean().reset_index(), g.std(ddof=0).reset_index()
    return moy[cles], moy.drop(columns=cles).to_numpy(np.float32), ect.drop(columns=cles).to_numpy(np.float32)


def charger_tuiles(cache: Path, spec: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Cache micro sans moyenne par image : une ligne par tuile."""
    extracteur, variante, mode = spec.split(":")
    assert mode == "tous"
    df = pd.read_parquet(Path(cache) / "micro" / f"{extracteur}__{variante}.parquet")
    cols = [c for c in df.columns if re.fullmatch(r"f\d+", c)]
    meta = df[["id_ind", "piece", "grossissement", "nom_image", "tuile"]].copy()
    meta["id_ind"] = meta["id_ind"].astype(str)
    meta["grossissement"] = meta["grossissement"].astype(str)
    return meta, df[cols].to_numpy(np.float32)


class Lanceur:
    def __init__(self, a):
        self.a = a
        self.ind = table_individus(charger_tableau(a.racine))
        self.ind = self.ind[self.ind["n_micro"] > 0].copy()
        self.lot_de = dict(zip(self.ind["id_ind"].astype(str), self.ind["lot"]))

    def run(self, features, meta, X, niveau, split, fabrique, texte, note=""):
        try:
            res = evaluer(meta, X, self.ind, niveau, split, classifieur=fabrique, n_jobs=self.a.jobs)
        except ValueError as e:
            print(f"[{features} {niveau} {split}] non évaluable : {e}", flush=True)
            return None
        rid = ""
        if self.a.consigner:
            rid = consigner(res, "micro", "micro", features, classifieur=texte,
                            note=f"{len(meta)} lignes" + (f" ; {note}" if note else ""))
        print(rid, features, "|", texte, "|", res.resume(), *res.remarques, flush=True)
        return res

    def reference(self):
        meta, X = charger_spec(self.a.cache, REF)
        return meta, avec_aux(meta, X, self.lot_de)


def texte_features(spec: str) -> str:
    e, v, m = spec.split(":")
    return f"{e} {v} x{m}"


def boucle(L: Lanceur, meta, Xa, configs, features=texte_features(REF), niveaux=("classe", "ordre"), note=""):
    for texte, fabrique in configs:
        for niveau in niveaux:
            for split in ("ind", "lot"):
                L.run(features, meta, Xa, niveau, split, fabrique, texte, note=note)


def exp_poids(L: Lanceur):
    meta, Xa = L.reference()
    boucle(L, meta, Xa, [("logreg C=1, poids égaux par coquillage", partial(PoidsEgaux, "coquillage")),
                         ("logreg C=1, poids égaux par lot", partial(PoidsEgaux, "lot"))],
           note="PISTE : le nombre d'images par coquillage va de 15 à 108")


def exp_horslot(L: Lanceur):
    meta, Xa = L.reference()
    boucle(L, meta, Xa, [(f"logreg C=1 après retrait de {k} directions de lot", partial(HorsLot, k)) for k in (2, 5)],
           note="PISTE : directions estimées sur les lots d'entraînement seulement")


def exp_tuiles(L: Lanceur):
    meta, X = charger_tuiles(L.a.cache, REF)
    boucle(L, meta, avec_aux(meta, X, L.lot_de), [("logreg C=1, une ligne par tuile", _sans_aux)],
           note="PISTE : 16 tuiles par image, sans moyenne par image")


class _sans_aux(_Base):
    def __init__(self, fabrique=classifieur_defaut):
        self.fabrique = fabrique

    def fit(self, X, y):
        self.modele_ = self.fabrique().fit(_decoupe(X)[0], y)
        self.classes_ = self.modele_.classes_
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(_decoupe(X)[0])


def exp_agregation(L: Lanceur):
    meta, Xa = L.reference()
    noms = {"geo": "moyenne géométrique", "mediane": "médiane", "vote": "vote des images"}
    boucle(L, meta, Xa, [(f"logreg C=1, images réunies par {noms[m]}", partial(Agregation, m)) for m in noms],
           note="PISTE : règle de réunion des images d'un coquillage (référence : moyenne des probabilités)")


def exp_ascendant(L: Lanceur):
    meta, Xa = L.reference()
    ids = meta["id_ind"].astype(str)
    codes = pd.Series(pd.factorize(ids)[0], index=ids.to_numpy()).groupby(level=0).first()
    ind = L.ind.set_index(L.ind["id_ind"].astype(str))
    chemin = ind[["classe", "ordre", "famille", "genre", "espece"]].astype(str).agg(" / ".join, axis=1)
    par_ordre = {int(codes[i]): str(ind.loc[i, "ordre"]) for i in codes.index if i in ind.index}
    par_chemin = {int(codes[i]): chemin[i] for i in codes.index if i in ind.index}
    note = "PISTE : les taxons fins rares (un seul coquillage) sont appris aussi"
    boucle(L, meta, Xa, [("classe déduite de l'ordre (logreg C=1 sur 7 ordres, probabilités additionnées)", partial(Ascendant, par_ordre))],
           niveaux=("classe",), note=note)
    boucle(L, meta, Xa, [("taxon déduit du chemin complet (logreg C=1 sur 11 chemins, probabilités additionnées)", partial(Ascendant, par_chemin))],
           niveaux=("classe", "ordre"), note=note)


def exp_descendant(L: Lanceur):
    meta, Xa = L.reference()
    ids = meta["id_ind"].astype(str)
    codes = pd.Series(pd.factorize(ids)[0], index=ids.to_numpy()).groupby(level=0).first()
    ind = L.ind.set_index(L.ind["id_ind"].astype(str))
    classe_de = {int(codes[i]): str(ind.loc[i, "classe"]) for i in codes.index if i in ind.index}
    boucle(L, meta, Xa, [("ordre pondéré par la classe (logreg C=1 sur l'ordre x logreg C=1 sur la classe, renormalisé)", partial(Descendant, classe_de))],
           niveaux=("ordre",), note="PISTE : la taxonomie en garde-fou (un ordre ne l'emporte que si sa classe est plausible)")


def exp_auto(L: Lanceur):
    blocs = []
    for spec in CANDIDATS:
        try:
            blocs.append((spec, charger_spec(L.a.cache, spec)))
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
    meta, X, tailles = aligner([b for _, b in blocs])
    noms = [texte_features(s) for s, _ in blocs]
    Xa = avec_aux(meta, X, L.lot_de)
    journal = Path("reports") / "choix_extracteur.jsonl"
    journal.unlink(missing_ok=True)
    for niveau in ("classe", "ordre"):
        for split in ("ind", "lot"):
            L.run("extracteur choisi-imbriqué xtous", meta, Xa, niveau, split,
                  partial(ChoixBloc, tailles, noms, journal=str(journal.resolve()), etiquette=f"{niveau}/{split}"),
                  f"logreg C=1, extracteur choisi par validation interne par lot parmi {len(noms)}",
                  note="PISTE : candidats " + ", ".join(n.split(" x")[0] for n in noms))
    if journal.exists():
        j = pd.DataFrame([json.loads(l) for l in journal.read_text(encoding="utf-8").splitlines()])
        print(j.groupby(["ou", "choix"]).size().unstack(fill_value=0).to_string(), flush=True)


def exp_robustesse(L: Lanceur):
    propre = charger_spec(L.a.cache, REF)
    for nom, quoi in PERTURBATIONS.items():
        spec = f"dinov2reg-b-{nom}:{REGLAGE}-mid-meanpatch:tous"
        try:
            meta, X, tailles = aligner([propre, charger_spec(L.a.cache, spec)])
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
            continue
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(texte_features(spec), meta, X, niveau, split, partial(PropreVersPerturbe, tailles[0]),
                      "logreg C=1 appris sur les images d'origine, testé sur les images perturbées",
                      note=f"ROBUSTESSE : {quoi} sur les images de test seulement")


def exp_augmente(L: Lanceur):
    propre = charger_spec(L.a.cache, REF)
    for noms, quoi in ((("sombre", "flou"), "assombries et floutées"), (tuple(PERTURBATIONS), "assombries, éclaircies, teintées et floutées")):
        try:
            meta, X, tailles = aligner([propre] + [charger_spec(L.a.cache, f"dinov2reg-b-{n}:{REGLAGE}-mid-meanpatch:tous") for n in noms])
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
            continue
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(texte_features(REF), meta, X, niveau, split, partial(Augmente, tailles[0]),
                      f"logreg C=1 appris sur les images d'origine et leurs copies {quoi}",
                      note=f"PISTE : augmentation par les réglages du microscope ({', '.join(noms)}), test sur les images d'origine")


def exp_durci(L: Lanceur):
    noms = list(PERTURBATIONS)
    meta, X, tailles = aligner([charger_spec(L.a.cache, REF)] + [charger_spec(L.a.cache, f"dinov2reg-b-{n}:{REGLAGE}-mid-meanpatch:tous") for n in noms])
    tous = tuple(range(len(noms) + 1))
    for k, nom in enumerate(noms, 1):
        for appris, quoi in ((tous, "et leurs copies assombries, éclaircies, teintées et floutées"),
                             (tuple(b for b in tous if b != k), "et leurs copies modifiées, sauf le réglage testé")):
            for niveau in ("classe", "ordre"):
                for split in ("ind", "lot"):
                    L.run(texte_features(f"dinov2reg-b-{nom}:{REGLAGE}-mid-meanpatch:tous"), meta, X, niveau, split, partial(Durci, tailles[0], appris, k),
                          f"logreg C=1 appris sur les images d'origine {quoi}, testé sur les images perturbées",
                          note=f"ROBUSTESSE après augmentation : {PERTURBATIONS[nom]} sur les images de test")


def exp_dose(L: Lanceur):
    """Courbe de robustesse à l'exposition : gains que ni le modèle d'origine ni le modèle durci n'ont vus (x 0,5, x 1,15, x 1,5).
    Le durci a appris sur les copies x 0,7 et x 1,3 : x 1,15 est entre ce qu'il a vu, x 0,5 et x 1,5 sont au-delà."""
    from .features import GAINS

    base = [charger_spec(L.a.cache, REF)] + [charger_spec(L.a.cache, f"dinov2reg-b-{n}:{REGLAGE}-mid-meanpatch:tous") for n in PERTURBATIONS]
    k = len(base)
    for nom, g in GAINS.items():
        spec = f"dinov2reg-b-{nom}:{REGLAGE}-mid-meanpatch:tous"
        try:
            meta, X, tailles = aligner(base + [charger_spec(L.a.cache, spec)])
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
            continue
        quoi = f"luminosité x {g}".replace(".", ",")
        for niveau in ("classe", "ordre"):
            L.run(texte_features(spec), meta, X, niveau, "lot", partial(Durci, tailles[0], (0,), k),
                  "logreg C=1 appris sur les images d'origine, testé sur les images perturbées",
                  note=f"ROBUSTESSE : {quoi} sur les images de test seulement")
            L.run(texte_features(spec), meta, X, niveau, "lot", partial(Durci, tailles[0], tuple(range(k)), k),
                  "logreg C=1 appris sur les images d'origine et leurs copies assombries, éclaircies, teintées et floutées, testé sur les images perturbées",
                  note=f"ROBUSTESSE après augmentation : {quoi} sur les images de test (gain jamais vu à l'entraînement)")


def exp_norme(L: Lanceur):
    """Robustesse par construction : modèle appris sur les tuiles en gris normalisé (moyenne et contraste fixés par tuile),
    testé sur les images surexposées puis normalisées de la même façon. Aucune copie à l'entraînement."""
    propre = charger_spec(L.a.cache, f"dinov2reg-b-grisnorm:{REGLAGE}-mid-meanpatch:tous")
    for nom, quoi in (("clairnorm", "luminosité x 1,3"), ("gain150norm", "luminosité x 1,5")):
        spec = f"dinov2reg-b-{nom}:{REGLAGE}-mid-meanpatch:tous"
        try:
            meta, X, tailles = aligner([propre, charger_spec(L.a.cache, spec)])
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
            continue
        for niveau in ("classe", "ordre"):
            L.run(texte_features(spec), meta, X, niveau, "lot", partial(PropreVersPerturbe, tailles[0]),
                  "logreg C=1 appris sur les images d'origine en gris normalisé, testé sur les images perturbées puis normalisées",
                  note=f"ROBUSTESSE par construction : {quoi} sur les images de test, puis gris, lumière et contraste égalisés par tuile")


def exp_recentrage(L: Lanceur):
    meta, Xa = L.reference()
    boucle(L, meta, Xa, [("logreg C=1 après recentrage de chaque lot sur sa moyenne", Recentre)],
           note="PISTE : adaptation au lot sans étiquette (le lot évalué est recentré sur sa propre moyenne)")


def exp_confondants(L: Lanceur):
    stats = f"texture:{REGLAGE}-stats:tous"
    meta, X, tailles = aligner([charger_spec(L.a.cache, REF), charger_spec(L.a.cache, stats)])
    for carres, quoi in ((False, ""), (True, " et leurs carrés")):
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(texte_features(REF), meta, X, niveau, split, partial(SansPriseDeVue, tailles[0], carres),
                      f"logreg C=1 après retrait de ce que prédisent luminosité, contraste, couleur et netteté{quoi}",
                      note=f"PISTE : régression linéaire des {tailles[0]} descripteurs sur {tailles[1]} statistiques de l'image{quoi}, ajustée sur l'entraînement")


# Colonnes de `texture.desc_stats` : gris (moyenne, écart-type, asymétrie, aplatissement), RVB moyen, RVB écart-type, netteté.
GROUPES_STATS = {"luminosité et contraste": (0, 1, 2, 3), "couleur": (4, 5, 6, 7, 8, 9), "netteté": (10,)}


def exp_confondants_detail(L: Lanceur):
    meta, X, tailles = aligner([charger_spec(L.a.cache, REF), charger_spec(L.a.cache, f"texture:{REGLAGE}-stats:tous")])
    assert tailles[1] == 11
    for quoi, cols in GROUPES_STATS.items():
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(texte_features(REF), meta, X, niveau, split, partial(SansPriseDeVue, tailles[0], False, cols),
                      f"logreg C=1 après retrait de ce que prédit : {quoi}",
                      note=f"PISTE : régression linéaire des descripteurs sur {len(cols)} statistique(s) de l'image, ajustée sur l'entraînement")


def exp_replique(L: Lanceur):
    """Réplique du retrait de la netteté (R783, R785) sur deux descriptions qui ne voient ni couleur ni exposition."""
    for nom in ("gris", "grisnorm"):
        spec = f"dinov2reg-b-{nom}:{REGLAGE}-mid-meanpatch:tous"
        try:
            meta, X, tailles = aligner([charger_spec(L.a.cache, spec), charger_spec(L.a.cache, f"texture:{REGLAGE}-stats:tous")])
        except FileNotFoundError as e:
            print("cache absent :", e, flush=True)
            continue
        for niveau in ("classe", "ordre"):
            L.run(texte_features(spec), meta, X, niveau, "lot", partial(SansPriseDeVue, tailles[0], False, GROUPES_STATS["netteté"]),
                  "logreg C=1 après retrait de ce que prédit : netteté",
                  note="RÉPLIQUE de R783 et R785 sur une description sans couleur ni exposition ; netteté mesurée sur l'image d'origine")


def exp_nettes(L: Lanceur):
    meta, X = charger_tuiles(L.a.cache, REF)
    ms, S = charger_tuiles(L.a.cache, f"texture:{REGLAGE}-stats:tous")
    cles = ["id_ind", "nom_image", "tuile"]
    j = meta[cles].assign(i=np.arange(len(meta))).merge(ms[cles].assign(j=np.arange(len(ms))), on=cles)
    print(f"{len(j)} tuiles communes sur {len(meta)}", flush=True)
    meta, X, nettete = meta.iloc[j["i"].to_numpy()].reset_index(drop=True), X[j["i"].to_numpy()], S[j["j"].to_numpy(), -1]
    e, v, _ = REF.split(":")
    for k, sens in ((8, "nettes"), (4, "nettes"), (8, "floues")):
        m, Xk = tuiles_choisies(meta, X, nettete, k, sens)
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(f"{e} {v} xtous-{sens}{k}", m, Xk, niveau, split, classifieur_defaut, "logreg C=1",
                      note=f"PISTE : les {k} tuiles les {'plus' if sens == 'nettes' else 'moins'} nettes de chaque image, sur 16")


def exp_dispersion(L: Lanceur):
    """La référence décrit une image par la moyenne de ses 16 tuiles. Ici on ajoute (ou on prend seul) l'écart-type entre tuiles :
    une image dont les tuiles se ressemblent toutes et une image hétérogène ont la même moyenne, pas la même dispersion."""
    meta, X = charger_tuiles(L.a.cache, REF)
    m, moy, ect = tuiles_dispersion(meta, X)
    e, v, _ = REF.split(":")
    for suffixe, Xk, quoi in (("moyenne+ecart", np.hstack([moy, ect]), "moyenne et écart-type des tuiles de chaque image, bout à bout"),
                              ("ecart", ect, "écart-type des tuiles de chaque image, sans la moyenne")):
        for niveau in ("classe", "ordre"):
            for split in ("ind", "lot"):
                L.run(f"{e} {v} xtous-{suffixe}", m, Xk, niveau, split, classifieur_defaut, "logreg C=1", note=f"PISTE : {quoi}")


class Episodique(_Base):
    """Apprentissage de métrique par épisodes : l'entraînement reproduit l'épreuve « lire un lot jamais vu ».

    À chaque épisode, les lots d'apprentissage sont partagés en deux au hasard ; un prototype par taxon est calculé
    sur la première moitié, et la projection est mise à jour pour que les images de la seconde moitié (d'autres lots)
    soient classées par le prototype le plus proche (similarité cosinus). episodes = 0 : témoin sans apprentissage
    (projection ACP + prototype cosinus)."""

    def __init__(self, dim: int = 64, episodes: int = 300, lr: float = 1e-3, decroissance: float = 1e-2, echelle: float = 10.0,
                 graine: int = 0, seul: str = "prototype"):
        # seul : sort d'un taxon tenu par un seul lot. "prototype" (premier essai) : jamais question ;
        # "coquillage" (retouche) : ses coquillages sont partagés entre appui et question.
        self.dim, self.episodes, self.lr, self.decroissance, self.echelle, self.graine = dim, episodes, lr, decroissance, echelle, graine
        self.seul = seul

    def _plonger(self, Z):
        import torch

        return torch.nn.functional.normalize(Z @ self.W_, dim=1)

    @staticmethod
    def _prototypes(E, y, lots, k):
        """Un prototype par taxon : moyenne des moyennes de lot (chaque lot pèse autant), renormalisée."""
        import torch

        P = []
        for c in range(k):
            ls = np.unique(lots[y == c])
            P.append(torch.stack([E[(y == c) & (lots == l)].mean(dim=0) for l in ls]).mean(dim=0))
        return torch.nn.functional.normalize(torch.stack(P), dim=1)

    def fit(self, X, y):
        import torch
        from sklearn.preprocessing import StandardScaler

        torch.manual_seed(self.graine)
        torch.set_num_threads(1)
        F, _, lots, coq = _decoupe(X)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        k = len(self.classes_)
        self.echelle_ = StandardScaler().fit(F)
        Z = torch.from_numpy(self.echelle_.transform(F).astype(np.float32))
        d = min(self.dim, Z.shape[1], Z.shape[0] - 1)
        _, _, vt = torch.linalg.svd(Z - Z.mean(dim=0), full_matrices=False)
        self.W_ = vt[:d].T.clone()
        lots_de = {c: np.unique(lots[yi == c]) for c in range(k)}
        appris = [c for c in range(k) if len(lots_de[c]) >= 2]
        coqs_de = {c: np.unique(coq[yi == c]) for c in range(k)}
        par_coq = [c for c in range(k) if c not in appris and self.seul == "coquillage" and len(coqs_de[c]) >= 2]
        self.n_episodes_ = 0
        if self.episodes and len(appris) + len(par_coq) >= 2:
            self.W_.requires_grad_(True)
            opt = torch.optim.Adam([self.W_], lr=self.lr, weight_decay=self.decroissance)
            rng = np.random.default_rng(self.graine)
            yt = torch.from_numpy(yi)
            for _ in range(self.episodes):
                appui = np.zeros(len(yi), bool)
                for c in range(k):
                    if c in par_coq:  # un seul lot : ce sont ses coquillages qu'on partage
                        cs = rng.permutation(coqs_de[c])
                        appui |= (yi == c) & np.isin(coq, cs[: rng.integers(1, len(cs))])
                        continue
                    ls = rng.permutation(lots_de[c])
                    n_appui = len(ls) if c not in appris else rng.integers(1, len(ls))  # au moins un lot de chaque côté
                    appui |= (yi == c) & np.isin(lots, ls[:n_appui])
                question = ~appui
                E = self._plonger(Z)
                P = self._prototypes(E[appui], yi[appui], lots[appui], k)
                poids = torch.tensor([1.0 if c in appris or c in par_coq else 0.0 for c in range(k)])
                perte = torch.nn.functional.cross_entropy(self.echelle * E[question] @ P.T, yt[question], weight=poids)
                opt.zero_grad()
                perte.backward()
                opt.step()
                self.n_episodes_ += 1
            self.W_ = self.W_.detach()
        with torch.no_grad():
            self.P_ = self._prototypes(self._plonger(Z), yi, lots, k)
        return self

    def predict_proba(self, X):
        import torch

        with torch.no_grad():
            Z = torch.from_numpy(self.echelle_.transform(_decoupe(X)[0]).astype(np.float32))
            return torch.softmax(self.echelle * self._plonger(Z) @ self.P_.T, dim=1).numpy().astype(np.float64)


def exp_episodique(L: Lanceur):
    meta, Xa = L.reference()
    boucle(L, meta, Xa, [("prototypes cosinus après projection apprise par épisodes entre lots (64 dim., 300 épisodes)", Episodique),
                         ("prototypes cosinus après projection ACP 64 (témoin sans épisodes)", partial(Episodique, 64, 0))],
           features=texte_features(REF) + "-episodes", note="APPROCHE : apprentissage de métrique par épisodes, lots d'appui et lots de question disjoints")


def exp_episodique2(L: Lanceur):
    meta, Xa = L.reference()
    boucle(L, meta, Xa, [("prototypes cosinus après projection apprise par épisodes (64 dim., 300 épisodes ; taxon d'un seul lot : coquillages partagés)",
                          partial(Episodique, seul="coquillage"))],
           features=texte_features(REF) + "-episodes2", note="APPROCHE : retouche des épisodes, décidée après le premier essai (DECISIONS)")


def exp_plus20_3(L: Lanceur):
    """Le coquillage 20_3 ajouté au jeu étiqueté : ses images micro sont dans le jeu du jury, son étiquette dans le
    tableau macro des étudiants (Gastéropode, Trochida). Juge à 28 coquillages, même description, même classifieur."""
    meta, X = charger_spec(L.a.cache, REF)
    mj, Xj = charger_spec(L.a.cache_jury, REF)
    garde = (mj["id_ind"].astype(str) == "20_3").to_numpy()
    tous = table_individus(charger_tableau(L.a.racine))
    ligne = tous[tous["id_ind"].astype(str) == "20_3"]
    assert garde.sum() > 0 and len(ligne) == 1 and ligne["ordre"].iloc[0] == "Trochida", (int(garde.sum()), ligne)
    L.ind = pd.concat([L.ind, ligne], ignore_index=True)
    L.lot_de["20_3"] = int(ligne["lot"].iloc[0])
    cols = [c for c in meta.columns if c in mj.columns]
    meta2 = pd.concat([meta[cols], mj.loc[garde, cols]], ignore_index=True)
    X2 = np.concatenate([X, Xj[garde]])
    print(f"20_3 : {int(garde.sum())} images micro ajoutées, {len(L.ind)} coquillages", flush=True)
    boucle(L, meta2, avec_aux(meta2, X2, L.lot_de), [("logreg C=1", _sans_aux)],
           features=texte_features(REF) + " + 20_3",
           note="DONNÉES DU JURY : 20_3 ajouté (images micro du jeu du jury, étiquette du tableau macro) ; 28 coquillages")


EXPS = {"plus20_3": exp_plus20_3, "poids": exp_poids, "horslot": exp_horslot, "tuiles": exp_tuiles, "agregation": exp_agregation,
        "ascendant": exp_ascendant, "auto": exp_auto, "robustesse": exp_robustesse,
        "augmente": exp_augmente, "recentrage": exp_recentrage, "dose": exp_dose, "replique": exp_replique, "descendant": exp_descendant, "norme": exp_norme,
        "durci": exp_durci, "confondants": exp_confondants, "nettes": exp_nettes, "confondants-detail": exp_confondants_detail, "dispersion": exp_dispersion, "episodique": exp_episodique, "episodique2": exp_episodique2}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--exp", nargs="+", choices=list(EXPS), required=True)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--cache-jury", type=Path, default=None, help="cache du jeu du jury (défaut : <cache>/jury)")
    p.add_argument("--consigner", action="store_true")
    a = p.parse_args()
    a.cache_jury = a.cache_jury or a.cache / "jury"
    L = Lanceur(a)
    for e in a.exp:
        print(f"== {e}", flush=True)
        EXPS[e](L)


if __name__ == "__main__":
    main()
