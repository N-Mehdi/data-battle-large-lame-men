"""T10 : repli hiérarchique. Un classifieur par niveau, lecture de haut en bas, arrêt dès que ça ne tient plus.

Règle de lecture pour un coquillage :
1. à chaque niveau, les probabilités de ses images sont moyennées (comme dans le juge) ;
2. on descend classe -> ordre -> famille -> genre -> espèce tant que
   (a) le taxon le plus probable du niveau est bien un descendant du taxon retenu au-dessus (cohérence), et
   (b) sa probabilité dépasse le seuil du niveau ;
3. sinon on s'arrête : la réponse est le dernier niveau retenu (« au moins un Gastéropode »).
Seuls les taxons d'au moins `min_ind` coquillages sont proposés : on ne propose pas un taxon qu'on n'a pas pu évaluer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nacre.data import INCONNU, NIVEAUX
from nacre.eval import classifieur_defaut, etiquettes


class ModeleHierarchique:
    def __init__(self, niveaux=NIVEAUX, min_ind: int = 3, classifieur=classifieur_defaut, seuils: dict | None = None,
                 seuil_defaut: float = 0.5):
        self.niveaux, self.min_ind, self.classifieur = list(niveaux), min_ind, classifieur
        self.seuils, self.seuil_defaut = dict(seuils or {}), seuil_defaut

    def fit(self, meta: pd.DataFrame, X: np.ndarray, individus: pd.DataFrame) -> "ModeleHierarchique":
        ids = meta["id_ind"].astype(str).to_numpy()
        self.modeles_, self.ancetres_ = {}, {}
        for k, niveau in enumerate(self.niveaux):
            if niveau not in individus.columns:
                continue
            lab, _ = etiquettes(individus, niveau, self.min_ind)
            if lab.nunique() < 2:
                continue
            m = np.isin(ids, lab.index)
            self.modeles_[niveau] = self.classifieur().fit(X[m], lab.reindex(ids[m]).to_numpy())
            # Ancêtres de chaque taxon du niveau, lus dans le tableau (un taxon a un seul chemin).
            connus = individus[individus["id_ind"].isin(lab.index)]
            for taxon, sous in connus.groupby(niveau):
                self.ancetres_[(niveau, taxon)] = {n: sous[n].iloc[0] for n in self.niveaux[:k]}
        return self

    def probas(self, meta: pd.DataFrame, X: np.ndarray) -> dict[str, pd.DataFrame]:
        """Par niveau : probabilités moyennes par coquillage (index id_ind, colonnes = taxons)."""
        ids = meta["id_ind"].astype(str).to_numpy()
        return {n: pd.DataFrame(clf.predict_proba(X), columns=clf.classes_).groupby(ids, sort=False).mean()
                for n, clf in self.modeles_.items()}

    def predict(self, meta: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
        """Une ligne par coquillage : pour chaque niveau le taxon le plus probable, sa probabilité, la décision
        (« retenu », « incertain », « incohérent », « non proposé »), puis `reponse` = chemin retenu."""
        P = self.probas(meta, X)
        ids = next(iter(P.values())).index
        lignes = []
        for i in ids:
            ligne, chemin, ouvert = {"id_ind": i}, {}, True
            for niveau in self.niveaux:
                if niveau not in P:
                    ligne[f"{niveau}_decision"] = "non proposé"
                    continue
                p = P[niveau].loc[i]
                taxon, proba = p.idxmax(), float(p.max())
                ligne[niveau], ligne[f"{niveau}_proba"] = taxon, round(proba, 3)
                coherent = all(chemin.get(n, v) == v for n, v in self.ancetres_[(niveau, taxon)].items())
                if not ouvert:
                    decision = "non lu"
                elif not coherent:
                    decision = "incohérent"
                elif proba < self.seuils.get(niveau, self.seuil_defaut):
                    decision = "incertain"
                else:
                    decision = "retenu"
                    chemin[niveau] = taxon
                ouvert = ouvert and decision == "retenu"
                ligne[f"{niveau}_decision"] = decision
            ligne["reponse"] = " > ".join(chemin.values()) if chemin else "indéterminé"
            ligne["niveau_atteint"] = list(chemin)[-1] if chemin else ""
            lignes.append(ligne)
        return pd.DataFrame(lignes)


def _centres(meta: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(X).groupby(meta["id_ind"].astype(str).to_numpy(), sort=False).mean()


# Alerte « nouveau taxon possible » : moins de 10 % des coquillages de référence sont aussi isolés (même convention que la garantie à 90 %).
SEUIL_NOUVEAU = 0.10


def nouveaute(meta_ref, X_ref, individus_ref, meta_new, X_new, k: int = 3, lots_new: dict | None = None) -> pd.DataFrame:
    """Le coquillage ressemble-t-il à quelque chose de connu ?

    Similarité cosinus (features centrées-réduites sur la référence) entre le vecteur moyen du coquillage et
    ceux des coquillages de référence. `rang_nouveaute` : part des coquillages de référence qui, comparés aux
    AUTRES LOTS seulement, ont un plus proche voisin au moins aussi lointain. Proche de 0 = plus isolé que tout
    ce qu'on connaît (taxon peut-être absent de la référence).
    `lots_new` (id_ind -> lot) : si le lot du coquillage est aussi dans la référence, le rang est calculé sur sa
    ressemblance HORS de ce lot (`sim_hors_lot`), comme pour les coquillages de référence ; sinon un voisin de lot
    le ferait passer pour connu. `sim_plus_proche` et `plus_proches` gardent tous les voisins.
    """
    ref, new = _centres(meta_ref, X_ref), _centres(meta_new, X_new)
    mu, sd = ref.mean(axis=0), ref.std(axis=0) + 1e-6
    norm = lambda d: ((d - mu) / sd).pipe(lambda z: z.div(np.linalg.norm(z, axis=1) + 1e-12, axis=0))
    R, N = norm(ref), norm(new)
    lots = individus_ref.set_index("id_ind")["lot"].reindex(R.index).to_numpy()
    S = R.to_numpy() @ R.to_numpy().T
    autre_lot = lots[:, None] != lots[None, :]
    repere = np.where(autre_lot, S, -np.inf).max(axis=1)  # plus proche voisin hors de son lot
    Sn = N.to_numpy() @ R.to_numpy().T
    info = individus_ref.set_index("id_ind")
    lignes = []
    for j, i in enumerate(N.index):
        ordre = np.argsort(-Sn[j])[:k]
        voisins = [f"{R.index[o]} ({' '.join(str(info.loc[R.index[o], n]) for n in ('ordre', 'genre') if n in info and info.loc[R.index[o], n] != INCONNU)}, {Sn[j, o]:.2f})"
                   for o in ordre]
        hors = Sn[j][lots != lots_new[i]] if lots_new and i in lots_new and (lots != lots_new[i]).any() else Sn[j]
        lignes.append({"id_ind": i, "sim_plus_proche": round(float(Sn[j].max()), 3), "sim_hors_lot": round(float(hors.max()), 3),
                       "rang_nouveaute": round(float((repere <= hors.max()).mean()), 2), "plus_proches": " ; ".join(voisins)})
    return pd.DataFrame(lignes)


def rares_proches(meta_ref, X_ref, individus_ref, meta_new, X_new, niveau: str = "ordre", k: int = 3, min_ind: int = 3,
                  lots_new: dict | None = None) -> dict[str, list[tuple[str, str, float]]]:
    """Taxons « rares » (moins de `min_ind` coquillages, donc non appris) à ne pas exclure, par ressemblance.

    Pour chaque coquillage : ses k plus proches voisins dans la référence, hors de son lot s'il y est (comme dans le
    banc `nacre.taxo.unique`) ; on rend ceux dont le taxon est rare : (taxon, coquillage de référence, ressemblance).
    Ce canal ne tranche jamais : il ajoute des candidats que le classifieur ne peut pas proposer.
    """
    ref, new = _centres(meta_ref, X_ref), _centres(meta_new, X_new)
    mu, sd = ref.mean(axis=0), ref.std(axis=0) + 1e-6
    norm = lambda d: ((d - mu) / sd).pipe(lambda z: z.div(np.linalg.norm(z, axis=1) + 1e-12, axis=0))
    R, N = norm(ref), norm(new)
    info = individus_ref.assign(id_ind=individus_ref["id_ind"].astype(str)).set_index("id_ind").reindex(R.index.astype(str))
    taxons, lots = info[niveau].astype(str).to_numpy(), info["lot"].to_numpy()
    effectif = pd.Series(taxons).value_counts()
    S = N.to_numpy() @ R.to_numpy().T
    sortie = {}
    for j, i in enumerate(N.index):
        s = S[j].copy()
        if lots_new and i in lots_new:
            s[lots == lots_new[i]] = -np.inf
        proches = [o for o in np.argsort(-s)[:k or None] if np.isfinite(s[o])]  # k = 0 : tous les voisins, du plus proche au plus lointain
        sortie[str(i)] = [(taxons[o], str(R.index[o]), round(float(s[o]), 2)) for o in proches
                          if taxons[o] != INCONNU and effectif[taxons[o]] < min_ind]
    return sortie
