"""Cartes d'explicabilité micro : où, dans l'image, le classifieur trouve ses indices.

Principe (exact, pas une approximation) : la description d'une image est la MOYENNE des jetons de patchs
(variantes `meanpatch` et `mid-meanpatch`) et le classifieur est LINÉAIRE (standardisation + régression
logistique). Le logit de l'image est donc la moyenne des logits de ses patchs : on peut l'écrire patch par
patch sans rien changer au modèle. La carte montre, pour chaque patch de 14 px, la marge
(logit de la classe retenue − logit de la classe concurrente).

Honnêteté : pour un coquillage d'entraînement, le classifieur est réappris SANS son lot (carte hors-lot).
Pour un coquillage du jury, il est appris sur tout l'entraînement. Aucun réglage n'est fait ici.

Sorties : reports/cartes_micro.csv (une ligne par image) et, par coquillage, deux bandes de trois images
(x200, x500, x1500) dans reports/figures/ : `carte_<niveau>_<id>_images.jpg`, `..._cartes.jpg` (par patch, signature
de position retirée) et `..._tuiles.jpg` (moyenne par tuile de 224 px).

    PYTHONPATH=src python -m nacre.micro.cartes --train <...>/dataset_etudiants --cache-train ~/work/cache \
        --test <...>/dataset_jury --cache-test ~/work/cache/jury --niveau classe
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.common.style import COULEUR_CLASSE, COULEUR_ORDRE, SERIE
from nacre.data import charger_tableau, table_individus
from nacre.eval.juge import classifieur_defaut, etiquettes
from nacre.micro.baseline import GROSSISSEMENTS, zone
from nacre.micro.experiences import charger_spec
from nacre.micro.tuiles import INCRUSTATIONS_MICRO, choisir_reparties, decouper, lire_image

PATCH = 14


def marges(jetons: np.ndarray, pipeline, a: str, b: str) -> np.ndarray:
    """jetons (..., D) -> marge par jeton entre les classes a et b (logit a − logit b). Linéaire en `jetons`."""
    norme, clf = pipeline[0], pipeline[-1]
    W, B = clf.coef_, clf.intercept_
    if W.shape[0] == 1:  # binaire : sklearn ne garde que la ligne de classes_[1]
        W, B = np.vstack([-W[0] / 2, W[0] / 2]), np.array([-B[0] / 2, B[0] / 2])
    classes = list(clf.classes_)
    w = (W[classes.index(a)] - W[classes.index(b)]) / norme.scale_
    return jetons @ w - float(norme.mean_ @ w) + float(B[classes.index(a)] - B[classes.index(b)])


def jetons_patchs(ext, tuiles: list[np.ndarray], sortie: str, lot_max: int = 16) -> np.ndarray:
    """(n, T, T, 3) uint8 -> (n, P, D) : jetons de patchs de la couche utilisée par la variante `sortie`."""
    import torch

    blocs = []
    with torch.no_grad():
        for i in range(0, len(tuiles), lot_max):
            x = torch.from_numpy(np.stack(tuiles[i:i + lot_max])).to(ext.device).permute(0, 3, 1, 2).float() / 255.0
            s = ext.model(pixel_values=(x - ext.moy) / ext.ecart, output_hidden_states=True)
            t = ext.norme_finale(s.hidden_states[ext.couche_mid]) if sortie.startswith("mid") else s.last_hidden_state
            blocs.append(t[:, 1 + ext.n_registres:].float().cpu().numpy())
    return np.concatenate(blocs)


def jetons_image(img: np.ndarray, ext, taille: int, reduction: int, sortie: str):
    """Toutes les tuiles valides de l'image (hors incrustations) et leurs jetons de patchs (n, P, D)."""
    tuiles = decouper(img, taille=taille, max_tuiles=0, reduction=reduction, exclure=INCRUSTATIONS_MICRO)
    return tuiles, jetons_patchs(ext, [t.pixels for t in tuiles], sortie)


def assembler(tuiles, M: np.ndarray, forme: tuple[int, int], reduction: int = 1) -> np.ndarray:
    """Marges par patch (n, P) -> carte sur la grille de patchs de l'image, NaN hors tuiles."""
    cote = int(round(M.shape[1] ** 0.5))
    carte = np.full((forme[0] // reduction // PATCH + 1, forme[1] // reduction // PATCH + 1), np.nan, np.float32)
    for t, m in zip(tuiles, M.reshape(len(tuiles), cote, cote)):
        y, x = int(round(t.y / PATCH)), int(round(t.x / PATCH))
        carte[y:y + cote, x:x + cote] = m
    return carte


def _rvb(hexa: str) -> np.ndarray:
    return np.array([int(hexa[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def superposer(img: np.ndarray, carte: np.ndarray, maxi: float, coul_a: str, coul_b: str, largeur: int = 683) -> np.ndarray:
    """Image en gris + carte divergente : teinte de la classe a là où la marge est positive, de b sinon ;
    l'opacité suit la valeur absolue (zéro = image nue, donc milieu neutre)."""
    from PIL import Image

    hauteur = round(img.shape[0] * largeur / img.shape[1])
    gris = np.asarray(Image.fromarray(img).convert("L").resize((largeur, hauteur)), np.float32)[..., None].repeat(3, 2)
    c = np.nan_to_num(carte, nan=0.0)
    ech = lambda z: np.asarray(Image.fromarray(z.astype(np.float32)).resize(  # noqa: E731
        (largeur, hauteur), Image.BILINEAR, box=(0, 0, img.shape[1] / PATCH, img.shape[0] / PATCH)))
    c = ech(c)
    alpha = (np.clip(np.abs(c) / maxi, 0, 1) * 0.75)[..., None]
    teinte = np.where(c[..., None] > 0, _rvb(coul_a), _rvb(coul_b))
    return (gris * (1 - alpha) + teinte * alpha).round().astype(np.uint8)


def couleurs(niveau: str, a: str, b: str) -> tuple[str, str]:
    table = {"classe": COULEUR_CLASSE, "ordre": COULEUR_ORDRE}.get(niveau, {})
    ca, cb = table.get(a, SERIE[0]), table.get(b, SERIE[1])
    return (ca, cb) if ca != cb else (SERIE[0], SERIE[1])


def main() -> None:
    from PIL import Image

    from nacre.micro.features import creer_extracteur

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--cache-train", type=Path, required=True)
    p.add_argument("--test", type=Path)
    p.add_argument("--cache-test", type=Path)
    p.add_argument("--spec", default="dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous")
    p.add_argument("--niveau", default="classe")
    p.add_argument("--coquillages", nargs="+", default=["6_1", "14_1", "16_1", "20_3", "20_6", "18_1", "4_1", "20_4", "20_5", "11_1"])
    p.add_argument("--figures", type=Path, default=Path("reports/figures"))
    p.add_argument("--sortie", type=Path, default=Path("reports/cartes_micro.csv"))
    a = p.parse_args()

    extracteur, variante, _ = a.spec.split(":")
    taille, reduction, n_cache, sortie = re.fullmatch(r"tile(\d+)-r(\d+)-n(\d+)-(.+)", variante).groups()
    taille, reduction, n_cache = int(taille), int(reduction), int(n_cache)
    if "meanpatch" not in sortie:
        raise SystemExit("cartes exactes seulement pour les variantes meanpatch (moyenne des patchs)")

    tab = {"train": charger_tableau(a.train)}
    racines, caches = {"train": a.train, "jury": a.test}, {"train": a.cache_train, "jury": a.cache_test}
    if a.test:
        tab["jury"] = charger_tableau(a.test)
    ind = table_individus(tab["train"])
    ind = ind[ind["n_micro"] > 0]
    lab, _ = etiquettes(ind, a.niveau)
    feats = {jeu: charger_spec(caches[jeu], a.spec) for jeu in tab}
    meta, X = feats["train"]
    ext = creer_extracteur(extracteur)

    # Passe 1 : jetons de toutes les images à montrer, et profil moyen par position dans la tuile.
    # Les jetons portent une signature de position (bords de tuile) identique d'une image à l'autre : affichée
    # telle quelle, elle dessine une grille. On la retire (jeton − profil de sa position + moyenne du profil) :
    # la moyenne des patchs, donc la marge de l'image, ne change pas.
    taches, somme, n_tot = [], 0.0, 0
    for ident in a.coquillages:
        jeu = next((j for j, t in tab.items() if (t["id_ind"].astype(str) == ident).any() and
                    (feats[j][0]["id_ind"] == ident).any()), None)
        if jeu is None:
            print("absent :", ident)
            continue
        t = tab[jeu]
        t = t[(t["id_ind"].astype(str) == ident) & (t["dossier"] == "micro")].assign(zone=lambda d: d["nom_image"].map(zone))
        complet = t.groupby("zone")["grossissement"].nunique()
        z0 = sorted(complet[complet == len(GROSSISSEMENTS)].index)[0]
        for g in GROSSISSEMENTS:
            r = t[(t["zone"] == z0) & (t["grossissement"].astype(str) == g)].iloc[0]
            img = lire_image(racines[jeu] / r["chemin"])
            tuiles, J = jetons_image(img, ext, taille, reduction, sortie)
            somme, n_tot = somme + J.sum(axis=0, dtype=np.float64), n_tot + len(J)
            taches.append(dict(ident=ident, jeu=jeu, g=g, nom=r["nom_image"], img=img, tuiles=tuiles, J=J.astype(np.float16)))
            print("jetons", ident, g, len(tuiles), "tuiles", flush=True)
    profil = (somme / n_tot).astype(np.float32)  # (P, D)
    centre = profil.mean(axis=0)

    # Passe 2 : un classifieur par coquillage (hors-lot pour l'entraînement), marges par patch, figures.
    lignes = []
    a.figures.mkdir(parents=True, exist_ok=True)
    for ident in dict.fromkeys(t["ident"] for t in taches):
        lot_taches = [t for t in taches if t["ident"] == ident]
        jeu = lot_taches[0]["jeu"]
        garde = meta["id_ind"].isin(lab.index).to_numpy()
        if jeu == "train":  # carte hors-lot : le classifieur n'a jamais vu ce lot
            garde = garde & ~meta["id_ind"].str.startswith(ident.split("_")[0] + "_").to_numpy()
        pipeline = classifieur_defaut().fit(X[garde], lab.loc[meta["id_ind"][garde]].to_numpy())
        m_t, X_t = feats[jeu]
        proba = pipeline.predict_proba(X_t[(m_t["id_ind"] == ident).to_numpy()]).mean(axis=0)
        ordre = np.argsort(-proba)
        cl_a, cl_b = pipeline[-1].classes_[ordre[0]], pipeline[-1].classes_[ordre[1]]
        coul_a, coul_b = couleurs(a.niveau, cl_a, cl_b)
        cartes, cartes_tuiles = [], []
        for t in lot_taches:
            J = t["J"].astype(np.float32)
            M = marges(J - profil + centre, pipeline, cl_a, cl_b)  # (n, P), même moyenne que marges(J)
            cartes.append(assembler(t["tuiles"], M, t["img"].shape, reduction))
            cartes_tuiles.append(assembler(t["tuiles"], np.repeat(M.mean(axis=1, keepdims=True), M.shape[1], axis=1),
                                           t["img"].shape, reduction))
            x_cache = X_t[(m_t["nom_image"] == t["nom"]).to_numpy()][0]
            comme_cache = J[choisir_reparties(len(J), n_cache)].mean(axis=(0, 1))
            par_tuile = M.mean(axis=1)
            lignes.append(dict(
                id_ind=ident, jeu=jeu, niveau=a.niveau, hors_lot=jeu == "train", vrai=lab.get(ident, ""),
                classe_retenue=cl_a, classe_concurrente=cl_b, proba_retenue=round(float(proba[ordre[0]]), 3),
                nom_image=t["nom"], grossissement=t["g"], n_tuiles=len(J), marge_image=round(float(M.mean()), 3),
                marge_image_cache=round(float(marges(x_cache, pipeline, cl_a, cl_b)), 3),
                part_patchs_pour=round(float((M > 0).mean()), 3), part_tuiles_pour=round(float((par_tuile > 0).mean()), 3),
                marge_brute=round(float(marges(J, pipeline, cl_a, cl_b).mean()), 3),
                ecart_cache=round(float(np.abs(comme_cache - x_cache).max()), 4)))
            print(lignes[-1], flush=True)
        images = [t["img"] for t in lot_taches]
        bande = lambda L: Image.fromarray(np.concatenate(L, axis=1))  # noqa: E731
        base = a.figures / f"carte_{a.niveau}_{ident}"
        bande([np.asarray(Image.fromarray(i).resize((683, round(i.shape[0] * 683 / i.shape[1])))) for i in images]).save(
            f"{base}_images.jpg", quality=88)
        for suffixe, L in (("cartes", cartes), ("tuiles", cartes_tuiles)):
            maxi = float(np.nanpercentile(np.abs(np.concatenate([c[np.isfinite(c)] for c in L])), 98))
            bande([superposer(i, c, maxi, coul_a, coul_b) for i, c in zip(images, L)]).save(f"{base}_{suffixe}.jpg", quality=88)

    res = pd.DataFrame(lignes)
    if a.sortie.exists():  # on garde les autres niveaux déjà calculés
        ancien = pd.read_csv(a.sortie, dtype={"id_ind": str})
        res = pd.concat([ancien[ancien["niveau"] != a.niveau], res], ignore_index=True)
    res.to_csv(a.sortie, index=False)
    print(res.groupby(["niveau", "id_ind"])[["proba_retenue", "marge_image", "marge_brute", "part_patchs_pour", "part_tuiles_pour", "ecart_cache"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
