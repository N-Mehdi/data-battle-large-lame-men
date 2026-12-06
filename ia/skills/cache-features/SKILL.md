---
name: cache-features
description: À utiliser pour calculer, nommer, sauvegarder ou relire des features d'images (DINO, PE-Core, C-RADIO, BioCLIP, MicroNet, textures, couleur-angle) : conventions de fichiers dans cache/ pour que les 3 Claude réutilisent les mêmes features sans les recalculer.
---

# Features en cache

Calcul lourd une seule fois (GPU Onyxia), puis tout le monde relit les fichiers.

## Nommage
`cache/<modalite>/<extracteur>__<variante>.parquet`
- `modalite` : `micro` ou `macro`
- `extracteur` : `dinov2reg-b`, `dinov3-b`, `dinov3-l`, `pecore-l`, `cradiov4-so400m`, `bioclip2`, `micronet-r50`, `texture`, `couleur-angle`...
- `variante` : ce qui change le calcul, ex. `tile224-cls`, `tile224-meanpatch`, `layer-mid`.

## Contenu (une ligne par image ou par tuile)
Colonnes obligatoires : `nom_image`, `lot`, `individu`, `id_ind`, `piece`, puis
- micro : `grossissement`, `tuile` (indice) ;
- macro : `angle_illumination`, `vitesse_obturation_s` (float), `ouverture` ;
- features : `f0 … fN` en float32.
Ne pas y mettre les labels taxonomiques : on les joint depuis le tableau au moment de l'évaluation.

## Fiche d'accompagnement
À côté, `<même nom>.json` : modèle Hugging Face exact, résolution, prétraitement, couche, date, machine, commit, durée de calcul.

## Règles
- Vérifier avant de calculer : si le fichier existe, le relire.
- Seed fixée, `model.eval()`, `torch.no_grad()`, même prétraitement pour tous les extracteurs d'un banc d'essai.
- `cache/` n'est jamais versionné. Pour partager entre machines, déposer le parquet sur le stockage Onyxia (S3) et noter le chemin dans le carnet du rôle.
- Ajouter une ligne dans le carnet du rôle (« Fichiers clés ») pour chaque nouveau cache.
