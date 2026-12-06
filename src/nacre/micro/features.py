"""Features DINOv2 avec registres (témoin) sur les tuiles micro, et écriture du cache.

Trois variantes calculées en une seule passe, chacune dans son parquet (skill cache-features) :
- `tile224-cls`          : jeton CLS de la dernière couche ;
- `tile224-meanpatch`    : moyenne des jetons de patchs de la dernière couche (registres exclus) ;
- `tile224-mid-meanpatch`: moyenne des jetons de patchs d'une couche intermédiaire.
Avec `symetries=True`, chaque vecteur est la moyenne sur les 8 rotations/symétries de la tuile
(suffixe `-d4` dans la variante).
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .tuiles import INCRUSTATIONS_MICRO, decouper, huit_symetries, lire_image

MODELE_DEFAUT = "facebook/dinov2-with-registers-base"
MOYENNE_IMAGENET = (0.485, 0.456, 0.406)
ECART_IMAGENET = (0.229, 0.224, 0.225)
COLONNES_ID = ["nom_image", "lot", "individu", "id_ind", "piece", "grossissement", "tuile"]


# Nom court (utilisé dans le nom du cache) -> modèle Hugging Face. DINOv3 : accès restreint (jeton HF).
MODELES = {
    "dinov2reg-s": "facebook/dinov2-with-registers-small",
    "dinov2reg-b": "facebook/dinov2-with-registers-base",
    "dinov2reg-l": "facebook/dinov2-with-registers-large",
    "dinov3-s": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3-b": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3-l": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}


CONVNEXT = {"convnextv2-b": "facebook/convnextv2-base-22k-224"}
COUCHES_SONDEES = (2, 4, 8, 10)  # avec la couche 6 (mid-meanpatch) et la 12 (meanpatch) : une sonde tous les deux blocs


def _gris01(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0


def _vers_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def pre_gris(t: np.ndarray) -> np.ndarray:
    """Niveaux de gris recopiés sur les trois canaux : plus aucune information de couleur."""
    return np.repeat(_vers_u8(_gris01(t) * 255.0)[..., None], 3, axis=-1)


def pre_grisnorm(t: np.ndarray) -> np.ndarray:
    """Gris, puis moyenne et contraste ramenés à des valeurs fixes par tuile : ni couleur, ni luminosité, ni contraste."""
    g = _gris01(t)
    g = (g - g.mean()) / (g.std() + 1e-6) * 0.18 + 0.45
    return np.repeat(_vers_u8(g * 255.0)[..., None], 3, axis=-1)


def pre_flou(t: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return _vers_u8(gaussian_filter(t.astype(np.float32), sigma=(1.5, 1.5, 0)))


NETTETE_CIBLE = -3.1  # log10 de la variance du laplacien (texture.desc_stats) : médiane du lot le moins net, à x1500


def _nettete(g: np.ndarray) -> float:
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.log10(lap.var() + 1e-12))


def pre_netegale(t: np.ndarray, cible: float = NETTETE_CIBLE) -> np.ndarray:
    """Netteté égalisée pour de bon : chaque tuile plus nette que la cible est floutée juste ce qu'il faut pour l'atteindre
    (flou gaussien, écart-type trouvé par dichotomie) ; une tuile déjà moins nette est laissée telle quelle.
    Un flou identique partout (« flou ») conserve le classement de netteté entre lots ; celui-ci l'efface."""
    from scipy.ndimage import gaussian_filter

    x = t.astype(np.float32)
    if _nettete(_gris01(x)) <= cible:
        return t
    bas, haut = 0.0, 8.0
    for _ in range(12):
        s = (bas + haut) / 2
        if _nettete(_gris01(gaussian_filter(x, sigma=(s, s, 0)))) > cible:
            bas = s
        else:
            haut = s
    return _vers_u8(gaussian_filter(x, sigma=(haut, haut, 0)))


# Prétraitements des tuiles avant le réseau. « gris », « grisnorm » : descriptions rendues insensibles par construction.
# Les quatre autres simulent un microscope réglé autrement (question 6) : on entraîne sur les images d'origine
# et on teste sur les images perturbées (nacre.micro.pistes, expérience « robustesse »).
PRETRAITEMENTS = {
    "gris": pre_gris,
    "grisnorm": pre_grisnorm,
    "sombre": lambda t: _vers_u8(t.astype(np.float32) * 0.7),
    "clair": lambda t: _vers_u8(t.astype(np.float32) * 1.3),
    "teinte": lambda t: _vers_u8(t.astype(np.float32) * np.array([1.10, 1.0, 0.90], np.float32)),
    "flou": pre_flou,
    "netegale": pre_netegale,
}
# Courbe de robustesse à l'exposition (nacre.micro.pistes, expérience « dose ») : gains jamais vus par le modèle durci.
GAINS = {"gain050": 0.5, "gain115": 1.15, "gain150": 1.5}
PRETRAITEMENTS.update({nom: (lambda t, g=g: _vers_u8(t.astype(np.float32) * g)) for nom, g in GAINS.items()})
# Surexposition puis gris normalisé (expérience « norme ») : la normalisation par tuile efface-t-elle un gain d'exposition ?
PRETRAITEMENTS.update({"clairnorm": lambda t: pre_grisnorm(_vers_u8(t.astype(np.float32) * 1.3)),
                       "gain150norm": lambda t: pre_grisnorm(_vers_u8(t.astype(np.float32) * 1.5))})


def _decomposer(nom: str) -> tuple[str, str | None]:
    """« dinov2reg-b-gris » -> (« dinov2reg-b », « gris ») ; « dinov2reg-b-couches » -> (« dinov2reg-b », « couches »)."""
    for suffixe in list(PRETRAITEMENTS) + ["couches"]:
        if nom.endswith("-" + suffixe) and nom[: -len(suffixe) - 1] in MODELES:
            return nom[: -len(suffixe) - 1], suffixe
    return nom, None


def variantes_de(nom: str) -> tuple:
    """Variantes écrites par un extracteur, sans charger son modèle."""
    base, suffixe = _decomposer(nom)
    if nom == "texture":
        return ("fft", "lbp", "glcm", "stats")
    if nom == "bioclip2":
        return ("cls", "meanpatch")
    if nom in CONVNEXT:
        return ExtracteurConvNext.variantes
    if suffixe == "couches":
        return tuple(f"c{k:02d}-meanpatch" for k in COUCHES_SONDEES) + ("mid-stdpatch",)
    return ExtracteurDinov2Reg.variantes


def creer_extracteur(nom: str, device: str | None = None):
    """Extracteur à partir de son nom court : `texture`, `bioclip2`, `convnextv2-b`, une clé de MODELES,
    ou une clé de MODELES suivie de `-couches` (sonde des couches) ou d'un prétraitement (`-gris`, `-flou`...)."""
    if nom == "texture":
        from .texture import ExtracteurTexture

        return ExtracteurTexture()
    if nom == "bioclip2":
        return ExtracteurOpenClip("hf-hub:imageomics/bioclip-2", device=device)
    if nom in CONVNEXT:
        return ExtracteurConvNext(CONVNEXT[nom], device=device)
    base, suffixe = _decomposer(nom)
    if suffixe == "couches":
        return ExtracteurDinov2Reg(MODELES[base], device=device, couches=COUCHES_SONDEES)
    return ExtracteurDinov2Reg(MODELES[base], device=device, pretraitement=suffixe)


class ExtracteurDinov2Reg:
    """ViT auto-supervisé gelé (DINOv2 avec registres, DINOv3) : jetons = CLS, registres, patchs."""

    variantes = ("cls", "meanpatch", "mid-meanpatch")

    def __init__(self, modele=MODELE_DEFAUT, device: str | None = None, couche_mid: int | None = None,
                 couches: tuple = (), pretraitement: str | None = None):
        """modele : nom Hugging Face, ou un modèle transformers déjà construit (tests).

        couches : si non vide, l'extracteur écrit à la place la moyenne des patchs de ces couches
        (`cNN-meanpatch`) et l'écart-type des patchs de la couche intermédiaire (`mid-stdpatch`).
        pretraitement : clé de PRETRAITEMENTS appliquée à chaque tuile avant le réseau."""
        from transformers import AutoModel

        torch.manual_seed(0)
        self.nom = modele if isinstance(modele, str) else type(modele).__name__
        self.model = AutoModel.from_pretrained(modele) if isinstance(modele, str) else modele
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        cfg = self.model.config
        self.n_registres = getattr(cfg, "num_register_tokens", 0)
        self.n_couches = cfg.num_hidden_layers
        self.couche_mid = couche_mid if couche_mid is not None else self.n_couches // 2
        self.norme_finale = getattr(self.model, "layernorm", None) or self.model.norm  # DINOv2 / DINOv3
        self.moy = torch.tensor(MOYENNE_IMAGENET, device=self.device).view(1, 3, 1, 1)
        self.ecart = torch.tensor(ECART_IMAGENET, device=self.device).view(1, 3, 1, 1)
        self.couches = tuple(couches)
        self.pretraitement = pretraitement
        if self.couches:
            self.variantes = tuple(f"c{k:02d}-meanpatch" for k in self.couches) + ("mid-stdpatch",)

    @torch.no_grad()
    def __call__(self, tuiles: list[np.ndarray]) -> dict[str, np.ndarray]:
        """tuiles : liste de (T, T, 3) uint8 -> {variante: (n, D) float32}."""
        if self.pretraitement:
            tuiles = [PRETRAITEMENTS[self.pretraitement](t) for t in tuiles]
        x = torch.from_numpy(np.stack(tuiles)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.moy) / self.ecart
        sortie = self.model(pixel_values=x, output_hidden_states=True)
        debut_patchs = 1 + self.n_registres
        if self.couches:
            res = {f"c{k:02d}-meanpatch": self.norme_finale(sortie.hidden_states[k])[:, debut_patchs:].mean(dim=1)
                   for k in self.couches}
            res["mid-stdpatch"] = self.norme_finale(sortie.hidden_states[self.couche_mid])[:, debut_patchs:].std(dim=1)
            return {k: v.float().cpu().numpy() for k, v in res.items()}
        # last_hidden_state passe par la layernorm finale ; hidden_states[k] est la sortie brute du bloc k.
        der = sortie.last_hidden_state
        # Même layernorm finale que la dernière couche (comme le backbone HF), pour des échelles comparables.
        mid = self.norme_finale(sortie.hidden_states[self.couche_mid])
        res = {
            "cls": der[:, 0],
            "meanpatch": der[:, debut_patchs:].mean(dim=1),
            "mid-meanpatch": mid[:, debut_patchs:].mean(dim=1),
        }
        return {k: v.float().cpu().numpy() for k, v in res.items()}

    def fiche(self) -> dict:
        return {"couche_mid": self.couche_mid, "n_couches": self.n_couches, "couches_sondees": list(self.couches),
                "pretraitement_tuile": self.pretraitement or "aucun",
                "pretraitement_modele": "normalisation ImageNet, pas de redimensionnement"}


class ExtracteurConvNext:
    """Réseau convolutif gelé (ConvNeXt V2) : une autre famille d'architecture que les ViT, réputée sensible à la texture."""

    variantes = ("meanpatch", "mid-meanpatch")

    def __init__(self, modele, device: str | None = None):
        from transformers import AutoModel

        torch.manual_seed(0)
        self.nom = modele if isinstance(modele, str) else type(modele).__name__
        self.model = AutoModel.from_pretrained(modele) if isinstance(modele, str) else modele
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.moy = torch.tensor(MOYENNE_IMAGENET, device=self.device).view(1, 3, 1, 1)
        self.ecart = torch.tensor(ECART_IMAGENET, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, tuiles: list[np.ndarray]) -> dict[str, np.ndarray]:
        x = torch.from_numpy(np.stack(tuiles)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.moy) / self.ecart
        sortie = self.model(pixel_values=x, output_hidden_states=True)
        res = {"meanpatch": sortie.pooler_output, "mid-meanpatch": sortie.hidden_states[-2].mean(dim=(2, 3))}
        return {k: v.float().cpu().numpy() for k, v in res.items()}

    def fiche(self) -> dict:
        return {"pretraitement_modele": "normalisation ImageNet, pas de redimensionnement",
                "meanpatch": "moyenne spatiale du dernier étage, après normalisation", "mid-meanpatch": "moyenne spatiale de l'avant-dernier étage"}


class ExtracteurOpenClip:
    """Encodeur image d'un modèle CLIP chargé par open_clip (BioCLIP 2) : embedding projeté et moyenne des patchs."""

    variantes = ("cls", "meanpatch")

    def __init__(self, nom_hub: str, device: str | None = None):
        import open_clip

        torch.manual_seed(0)
        self.nom = nom_hub
        self.model, _, _ = open_clip.create_model_and_transforms(nom_hub)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.model.visual.output_tokens = True
        v = self.model.visual
        self.moy = torch.tensor(getattr(v, "image_mean", None) or (0.48145466, 0.4578275, 0.40821073), device=self.device).view(1, 3, 1, 1)
        self.ecart = torch.tensor(getattr(v, "image_std", None) or (0.26862954, 0.26130258, 0.27577711), device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, tuiles: list[np.ndarray]) -> dict[str, np.ndarray]:
        x = torch.from_numpy(np.stack(tuiles)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.moy) / self.ecart
        projete, jetons = self.model.visual(x)
        return {"cls": projete.float().cpu().numpy(), "meanpatch": jetons.mean(dim=1).float().cpu().numpy()}

    def fiche(self) -> dict:
        return {"pretraitement_modele": "normalisation CLIP, pas de redimensionnement",
                "cls": "embedding image projeté (espace commun image-texte)", "meanpatch": "moyenne des jetons de patchs avant projection"}


def _features_image(ext, tuiles, symetries: bool, lot_max: int) -> dict[str, np.ndarray]:
    if not symetries:
        morceaux = [ext([t.pixels for t in tuiles[i : i + lot_max]]) for i in range(0, len(tuiles), lot_max)]
        return {k: np.concatenate([m[k] for m in morceaux]) for k in morceaux[0]}
    pas = max(1, lot_max // 8)  # 8 symétries par tuile dans chaque lot
    morceaux = []
    for i in range(0, len(tuiles), pas):
        groupe = tuiles[i : i + pas]
        f = ext([s for t in groupe for s in huit_symetries(t.pixels)])
        morceaux.append({k: v.reshape(len(groupe), 8, -1).mean(axis=1) for k, v in f.items()})
    return {k: np.concatenate([m[k] for m in morceaux]) for k in morceaux[0]}


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "inconnu"


def chemins_cache(
    dossier_cache: Path,
    taille: int,
    symetries: bool,
    reduction: int = 1,
    max_tuiles: int = 16,
    extracteur: str = "dinov2reg-b",
    essai: bool = False,
    variantes: tuple = ("cls", "meanpatch", "mid-meanpatch"),
) -> dict[str, Path]:
    """Tout ce qui change le calcul est dans le nom : deux réglages ne partagent jamais un fichier.

    Ex. dinov2reg-b__tile224-r1-n16-cls.parquet ; un essai partiel va dans <cache>/essai/.
    """
    base = Path(dossier_cache) / ("essai" if essai else "") / "micro"
    reglage = f"tile{taille}-r{reduction}-n{max_tuiles}"
    suffixe = "-d4" if symetries else ""
    return {v: base / f"{extracteur}__{reglage}-{v}{suffixe}.parquet" for v in variantes}


def calculer_cache(
    images: pd.DataFrame,
    racine_images: str | Path,
    dossier_cache: str | Path = "cache",
    modele=MODELE_DEFAUT,
    taille: int = 224,
    max_tuiles: int = 16,
    reduction: int = 1,
    symetries: bool = False,
    lot_max: int = 32,
    device: str | None = None,
    forcer: bool = False,
    limite: int | None = None,
    maxi: float | None = None,
    extracteur: str = "dinov2reg-b",
    exclure: tuple = INCRUSTATIONS_MICRO,
    ext=None,
) -> dict[str, Path]:
    """Calcule les features de toutes les images micro et écrit un parquet + un json par variante.

    images : une ligne par image micro, colonnes COLONNES_ID sauf `tuile`, plus `chemin`
             (relatif à racine_images ou absolu).
    Si les fichiers existent déjà et forcer=False, ne recalcule rien (skill cache-features).
    limite : n premières images seulement ; écrit sous <cache>/essai/ pour ne jamais passer pour le cache complet.
    maxi : valeur du blanc, commune à tout le jeu (voir tuiles.lire_image).
    Une image illisible est notée dans le json (`erreurs`) sans arrêter le calcul.
    """
    if ext is None and not isinstance(modele, str):  # modèle transformers déjà construit (tests)
        ext = ExtracteurDinov2Reg(modele, device=device)
    variantes = ext.variantes if ext is not None else variantes_de(extracteur)
    sorties = chemins_cache(Path(dossier_cache), taille, symetries, reduction, max_tuiles, extracteur, bool(limite), variantes)
    if not forcer and all(p.exists() for p in sorties.values()):
        print("Cache déjà présent, rien à calculer :", *sorties.values(), sep="\n  ")
        return sorties

    manquantes = [c for c in COLONNES_ID[:-1] + ["chemin"] if c not in images.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans le tableau des images : {manquantes}")
    if limite:
        images = images.head(limite)

    if ext is None:
        # `modele` explicite (autre que le défaut) : ViT de la famille DINO ; sinon le registre par nom court.
        ext = ExtracteurDinov2Reg(modele, device=device) if modele != MODELE_DEFAUT else creer_extracteur(extracteur, device)
    debut = time.time()
    lignes, feats = [], {v: [] for v in sorties}
    sans_tuile, erreurs = [], {}
    for n, row in enumerate(images.itertuples(index=False), 1):
        chemin = Path(row.chemin)
        if not chemin.is_absolute():
            chemin = Path(racine_images) / chemin
        try:
            tuiles = decouper(lire_image(chemin, maxi=maxi), taille=taille, max_tuiles=max_tuiles, reduction=reduction,
                              exclure=exclure)
        except Exception as e:  # un TIFF illisible ne doit pas faire perdre tout le calcul
            erreurs[str(chemin)] = f"{type(e).__name__}: {e}"
            print(f"ERREUR {chemin} : {erreurs[str(chemin)]}", flush=True)
            continue
        if not tuiles:
            sans_tuile.append(str(chemin))
            continue
        f = _features_image(ext, tuiles, symetries, lot_max)
        for v in sorties:
            feats[v].append(f[v])
        for t in tuiles:
            lignes.append({c: getattr(row, c) for c in COLONNES_ID[:-1]} | {"tuile": t.indice})
        if n % 20 == 0 or n == len(images):
            print(f"{n}/{len(images)} images, {len(lignes)} tuiles, {time.time() - debut:.0f} s", flush=True)

    if sans_tuile or erreurs:
        print(f"ATTENTION : {len(sans_tuile)} images sans tuile valide, {len(erreurs)} illisibles.")
        perdues = images[images["chemin"].map(lambda c: str(Path(racine_images) / c) if not Path(c).is_absolute() else str(c))
                         .isin(set(sans_tuile) | set(erreurs))]
        if len(perdues):
            print("Par grossissement :", perdues["grossissement"].value_counts().to_dict())
    if not lignes:
        raise RuntimeError("Aucune tuile extraite : vérifier les chemins, la taille et `maxi` des images.")
    duree = time.time() - debut
    ids = pd.DataFrame(lignes)
    ids["id_ind"] = ids["id_ind"].astype(str)
    for v, chemin in sorties.items():
        x = np.concatenate(feats[v]).astype(np.float32)
        df = pd.concat([ids, pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])], axis=1)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(chemin, index=False)
        fiche = {
            "modele_hf": ext.nom,
            "variante": v,
            "resolution_tuile": taille,
            "reduction": reduction,
            "max_tuiles_par_image": max_tuiles,
            "symetries_d4": symetries,
            "pretraitement": "TIFF -> uint8 (plage du type, pas de normalisation par image), "
            "grille centrée sans chevauchement, tuiles >50% saturées ou noires écartées",
            **ext.fiche(),
            "n_images": int(ids["nom_image"].nunique()),
            "n_tuiles": len(ids),
            "maxi": maxi,
            "zones_exclues_relatives": [list(b) for b in exclure],
            "images_sans_tuile": sans_tuile,
            "erreurs": erreurs,
            "dimension": int(x.shape[1]),
            "date": datetime.now().isoformat(timespec="seconds"),
            "machine": f"{platform.node()} / {ext.device}",
            "commit": _commit(),
            "duree_s": round(duree, 1),
        }
        chemin.with_suffix(".json").write_text(json.dumps(fiche, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Écrit en {duree:.0f} s :", *sorties.values(), sep="\n  ")
    return sorties
