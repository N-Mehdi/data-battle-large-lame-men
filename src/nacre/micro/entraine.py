"""Deux structures jamais essayées avant le 5 déc. (règles de lecture : DECISIONS, sam 5 déc., « AVANT de lancer »).

1. « second ordre » : la covariance des patchs de la couche intermédiaire, au lieu de leur moyenne (descripteur
   classique de texture). Les patchs sont projetés sur k directions aléatoires fixes (graine 0) ; on garde le
   triangle supérieur de la matrice k x k. Écrit un cache au format habituel (`dinov2reg-b-cov__...-mid-cov64`).
2. « réseau entraîné » : les deux derniers blocs du réseau, sa norme finale et une tête linéaire sont entraînés,
   pli par pli, sur les lots d'apprentissage ; les blocs du dessous restent gelés. Pour ne pas refaire leur calcul
   à chaque pli, leur sortie (les jetons à l'entrée de l'avant-dernier bloc) est écrite une fois sur disque.

    PYTHONPATH=src python -m nacre.micro.entraine preparer --racine <...>/dataset_etudiants --cache ~/work/cache
    PYTHONPATH=src python -m nacre.micro.entraine evaluer --racine <...>/dataset_etudiants --cache ~/work/cache \
        --niveaux classe ordre --consigner

`preparer` fait les deux en un seul passage sur les images. Le fichier de jetons (6 Go) reste dans le cache, jamais dans git.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin

from .features import MODELE_DEFAUT, ExtracteurDinov2Reg, calculer_cache

REGLAGE = "tile224-r1-n16"
NOM_COV = "dinov2reg-b-cov"
NOM_ENTRAINE = "dinov2reg-b-entraine"


def fichier_jetons(cache: Path) -> Path:
    return Path(cache) / "micro" / f"dinov2reg-b__{REGLAGE}-jetons-avant-derniers-blocs.npy"


class ExtracteurSecondOrdre(ExtracteurDinov2Reg):
    """Covariance des patchs de la couche intermédiaire ; au passage, écrit les jetons d'entrée des derniers blocs."""

    def __init__(self, modele=MODELE_DEFAUT, device: str | None = None, k: int = 64, blocs: int = 2,
                 jetons: Path | None = None, n_max: int = 0):
        super().__init__(modele, device=device)
        d = self.model.config.hidden_size
        self.k = min(k, d)
        g = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(d, self.k, generator=g))
        self.projection = q.to(self.device)  # d x k, colonnes orthonormées
        self.triangle = torch.triu_indices(self.k, self.k)
        self.variantes = (f"mid-cov{self.k}",)
        self.blocs, self.chemin_jetons, self.n_max, self.pos, self.jetons = blocs, jetons, n_max, 0, None

    @torch.no_grad()
    def __call__(self, tuiles: list[np.ndarray]) -> dict[str, np.ndarray]:
        x = torch.from_numpy(np.stack(tuiles)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.moy) / self.ecart
        sortie = self.model(pixel_values=x, output_hidden_states=True)
        mid = self.norme_finale(sortie.hidden_states[self.couche_mid])[:, 1 + self.n_registres:]
        z = mid @ self.projection
        z = z - z.mean(dim=1, keepdim=True)
        cov = z.transpose(1, 2) @ z / (z.shape[1] - 1)
        if self.chemin_jetons is not None:
            h = sortie.hidden_states[self.n_couches - self.blocs]  # entrée du premier bloc entraîné
            if self.jetons is None:
                self.chemin_jetons.parent.mkdir(parents=True, exist_ok=True)
                self.jetons = np.lib.format.open_memmap(self.chemin_jetons, mode="w+", dtype=np.float16,
                                                        shape=(self.n_max, h.shape[1], h.shape[2]))
            self.jetons[self.pos: self.pos + len(h)] = h.cpu().numpy().astype(np.float16)
            self.pos += len(h)
        return {self.variantes[0]: cov[:, self.triangle[0], self.triangle[1]].float().cpu().numpy()}

    def fiche(self) -> dict:
        return super().fiche() | {"second_ordre": f"covariance des patchs, {self.k} directions aléatoires (graine 0)",
                                  "jetons_ecrits": self.pos}


def preparer(racine: Path, cache: Path, modele=MODELE_DEFAUT, max_tuiles: int = 16, limite: int | None = None, k: int = 64,
             images: pd.DataFrame | None = None, exclure=None) -> dict:
    """Un passage sur les images : cache de covariance + fichier de jetons. Renvoie les chemins."""
    from .cache_dinov2 import lister_images_micro

    if images is None:
        images = lister_images_micro(racine)
    jetons = fichier_jetons(Path(cache) / ("essai" if limite else ""))
    ext = ExtracteurSecondOrdre(modele, k=k, jetons=jetons, n_max=len(images.head(limite) if limite else images) * max_tuiles)
    options = {} if exclure is None else {"exclure": exclure}
    sorties = calculer_cache(images, racine, cache, max_tuiles=max_tuiles, extracteur=NOM_COV, ext=ext, limite=limite,
                             forcer=True, **options)
    ext.jetons.flush()
    jetons.with_suffix(".json").write_text(json.dumps({"n_tuiles": ext.pos, "forme": list(ext.jetons.shape[1:]), "blocs": ext.blocs}),
                                           encoding="utf-8")
    return {"cov": next(iter(sorties.values())), "jetons": jetons, "n_tuiles": ext.pos}


def _avancer(blocs, norme, h):
    for b in blocs:
        s = b(h)
        h = s[0] if isinstance(s, tuple) else s
    return norme(h)


class ReseauEntraine(BaseEstimator, ClassifierMixin):
    """Derniers blocs du réseau + norme finale + tête linéaire, entraînés sur les lignes reçues.

    X ne contient pas de features : une colonne, le numéro de l'image. Les jetons sont lus dans `fichier`
    (une ligne par tuile) ; `debuts[i]` et `comptes[i]` donnent les tuiles de l'image i.
    blocs = 0 : seule la tête est entraînée (témoin : même optimiseur, réseau gelé).
    """

    def __init__(self, fichier, debuts, comptes, modele=MODELE_DEFAUT, blocs: int = 2, epoques: int = 4, tuiles: int = 4,
                 lot: int = 32, lr_blocs: float = 2e-5, lr_tete: float = 1e-3, decroissance: float = 0.05, fils: int = 0,
                 graine: int = 0, bavard: bool = True):
        self.fichier, self.debuts, self.comptes, self.modele = fichier, debuts, comptes, modele
        self.blocs, self.epoques, self.tuiles, self.lot = blocs, epoques, tuiles, lot
        self.lr_blocs, self.lr_tete, self.decroissance, self.fils, self.graine, self.bavard = lr_blocs, lr_tete, decroissance, fils, graine, bavard

    def _lire(self, lignes):
        ordre = np.argsort(lignes)
        x = np.asarray(self._jetons[np.asarray(lignes)[ordre]], dtype=np.float32)
        return torch.from_numpy(x[np.argsort(ordre)])

    def fit(self, X, y):
        from transformers import AutoModel

        torch.manual_seed(self.graine)
        if self.fils:
            torch.set_num_threads(self.fils)
        images = np.asarray(X)[:, 0].astype(int)
        self.classes_ = np.unique(y)
        cible = np.searchsorted(self.classes_, y)
        self._jetons = np.load(self.fichier, mmap_mode="r")
        base = AutoModel.from_pretrained(self.modele) if isinstance(self.modele, str) else self.modele
        n_entraines = self._jetons_blocs()
        self.blocs_ = copy.deepcopy(base.encoder.layer[len(base.encoder.layer) - n_entraines:])
        self.norme_ = copy.deepcopy(getattr(base, "layernorm", None) or base.norm)
        self.debut_patchs_ = 1 + getattr(base.config, "num_register_tokens", 0)
        self.tete_ = torch.nn.Linear(base.config.hidden_size, len(self.classes_))
        torch.nn.init.zeros_(self.tete_.weight), torch.nn.init.zeros_(self.tete_.bias)
        gele = self.blocs == 0
        for p in list(self.blocs_.parameters()) + list(self.norme_.parameters()):
            p.requires_grad_(not gele)
        p_tete = list(self.tete_.parameters())
        p_blocs = [] if gele else list(self.blocs_.parameters()) + list(self.norme_.parameters())
        groupes = [{"params": p_tete, "lr": self.lr_tete}] + ([{"params": p_blocs, "lr": self.lr_blocs}] if p_blocs else [])
        opt = torch.optim.AdamW(groupes, weight_decay=self.decroissance)
        par_epoque = math.ceil(sum(min(self.tuiles, self.comptes[i]) for i in images) / self.lot)
        total = self.epoques * par_epoque
        montee = max(1, total // 10)
        pas_de = lambda s: (s + 1) / montee if s < montee else 0.5 * (1 + math.cos(math.pi * (s - montee) / max(1, total - montee)))
        plan = torch.optim.lr_scheduler.LambdaLR(opt, pas_de)
        effectifs = np.bincount(cible, minlength=len(self.classes_))
        poids = torch.tensor(len(cible) / (len(self.classes_) * effectifs), dtype=torch.float32)
        self.blocs_.train(not gele), self.norme_.train(not gele)
        for e in range(self.epoques):
            debut, rng, pertes = time.time(), np.random.default_rng(self.graine + e), []
            lignes, etiq = [], []
            for i, c in zip(images, cible):
                choix = rng.choice(self.comptes[i], size=min(self.tuiles, self.comptes[i]), replace=False)
                lignes += list(self.debuts[i] + choix)
                etiq += [c] * len(choix)
            lignes, etiq = np.array(lignes), np.array(etiq)
            melange = rng.permutation(len(lignes))
            for a in range(0, len(melange), self.lot):
                sel = melange[a: a + self.lot]
                with torch.set_grad_enabled(not gele):
                    h = _avancer(self.blocs_, self.norme_, self._lire(lignes[sel]))
                perte = torch.nn.functional.cross_entropy(self.tete_(h[:, self.debut_patchs_:].mean(dim=1)),
                                                          torch.from_numpy(etiq[sel]).long(), weight=poids)
                opt.zero_grad()
                perte.backward()
                torch.nn.utils.clip_grad_norm_(p_tete + p_blocs, 1.0)
                opt.step()
                plan.step()
                pertes.append(perte.item())
            if self.bavard:
                print(f"  époque {e + 1}/{self.epoques} : {len(lignes)} tuiles, perte {np.mean(pertes):.3f}, {time.time() - debut:.0f} s", flush=True)
        self.blocs_.eval(), self.norme_.eval()
        return self

    def _jetons_blocs(self) -> int:
        """Nombre de blocs à rejouer au-dessus des jetons écrits (lu dans la fiche à côté du fichier)."""
        fiche = Path(self.fichier).with_suffix(".json")
        return json.loads(fiche.read_text(encoding="utf-8"))["blocs"] if fiche.exists() else max(self.blocs, 2)

    @torch.no_grad()
    def predict_proba(self, X):
        images = np.asarray(X)[:, 0].astype(int)
        P = np.zeros((len(images), len(self.classes_)))
        for j, i in enumerate(images):
            h = _avancer(self.blocs_, self.norme_, self._lire(np.arange(self.debuts[i], self.debuts[i] + self.comptes[i])))
            P[j] = torch.softmax(self.tete_(h[:, self.debut_patchs_:].mean(dim=1)), dim=1).mean(dim=0).numpy()
        return P

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def images_du_cache(chemin_cov: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Une ligne par image, dans l'ordre du fichier de jetons : (meta, debuts, comptes)."""
    t = pd.read_parquet(chemin_cov, columns=["id_ind", "piece", "grossissement", "nom_image"])
    t["id_ind"] = t["id_ind"].astype(str)
    cle = t["id_ind"] + "|" + t["piece"].astype(str) + "|" + t["grossissement"].astype(str) + "|" + t["nom_image"].astype(str)
    nouveau = (cle != cle.shift()).to_numpy()
    debuts = np.flatnonzero(nouveau)
    comptes = np.diff(np.append(debuts, len(t)))
    assert cle.iloc[debuts].is_unique, "les tuiles d'une image doivent être contiguës dans le cache"
    return t.iloc[debuts].reset_index(drop=True), debuts, comptes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=["preparer", "evaluer"])
    p.add_argument("--racine", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--limite", type=int, default=None, help="preparer : n premières images (essai, sous cache/essai)")
    p.add_argument("--niveaux", nargs="+", default=["classe", "ordre"])
    p.add_argument("--blocs", type=int, default=2, help="2 : deux derniers blocs entraînés ; 0 : tête seule (témoin gelé)")
    p.add_argument("--epoques", type=int, default=4)
    p.add_argument("--tuiles", type=int, default=4)
    p.add_argument("--fils", type=int, default=0)
    p.add_argument("--note", default="")
    p.add_argument("--consigner", action="store_true")
    a = p.parse_args()
    if a.etape == "preparer":
        if a.fils:
            torch.set_num_threads(a.fils)
        print(preparer(a.racine, a.cache, limite=a.limite), flush=True)
        return

    from nacre.data import charger_tableau, table_individus
    from nacre.eval import consigner, evaluer

    ind = table_individus(charger_tableau(a.racine))
    ind = ind[ind["n_micro"] > 0].copy()
    meta, debuts, comptes = images_du_cache(Path(a.cache) / "micro" / f"{NOM_COV}__{REGLAGE}-mid-cov64.parquet")
    X = np.arange(len(meta), dtype=np.float64)[:, None]
    fabrique = lambda: ReseauEntraine(fichier_jetons(a.cache), debuts, comptes, blocs=a.blocs, epoques=a.epoques,
                                      tuiles=a.tuiles, fils=a.fils)
    if a.blocs:
        texte = f"{a.blocs} derniers blocs entraînés + tête linéaire ({a.epoques} époques, {a.tuiles} tuiles par image)"
    else:
        texte = f"tête linéaire seule, réseau gelé ({a.epoques} époques, {a.tuiles} tuiles par image)"
    for niveau in a.niveaux:
        debut = time.time()
        res = evaluer(meta, X, ind, niveau, "lot", classifieur=fabrique, n_jobs=1)
        rid = ""
        if a.consigner:
            rid = consigner(res, "micro", "micro", f"{NOM_ENTRAINE} {REGLAGE}-meanpatch xtous", classifieur=texte,
                            note=f"{len(meta)} lignes ; {time.time() - debut:.0f} s" + (f" ; {a.note}" if a.note else ""))
        print(rid, niveau, "|", texte, "|", res.resume(), *res.remarques, flush=True)


if __name__ == "__main__":
    main()
