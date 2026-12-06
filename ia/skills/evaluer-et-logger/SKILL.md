---
name: evaluer-et-logger
description: À utiliser pour tout chiffre de performance (précision, F1, comparaison de modèles, ablation) : passe par le juge commun, évalue par coquillage, calcule l'intervalle et ajoute la ligne dans memory/RESULTS.md. Aucun score ne doit être annoncé sans cette procédure.
---

# Évaluer et consigner un résultat

1. **Données d'entrée** : une ligne par image ou par coquillage, avec la colonne `id_ind = f"{lot}_{individu}"`, le label du niveau visé et les features (depuis `cache/`, skill `cache-features`).
2. **Juge commun** (`src/nacre/eval/`, maintenu par `data-juge`) : utiliser ses fonctions, ne pas recoder un split.
   - Découpage : `GroupKFold` sur `id_ind` (split `ind`) ; variante plus stricte par lot (split `lot`) quand c'est pertinent.
   - Agrégation : prédictions moyennées par coquillage avant le score.
   - Taxons avec < 3 individus : regroupés en « autre » ou remontés au niveau supérieur.
   - Métriques : balanced accuracy et F1 macro au niveau coquillage ; IC95 par bootstrap sur les individus (1 000 tirages).
   - Hyperparamètres : réglés à l'intérieur des folds d'entraînement uniquement.
   - Mêmes folds pour toutes les options (graine fixe du juge) : deux lignes de RESULTS se comparent alors coquillage par coquillage.
   - Si le juge n'existe pas encore : n'invente pas un split ad hoc, crée ou réserve la tâche T02 pour `data-juge`.
3. **Contrôles avant de consigner** : nombre d'individus évalués ; aucun `id_ind` à la fois en train et test (assert) ; score d'un classifieur majoritaire comme repère.
4. **Consigner** : ajouter UNE ligne à la fin du tableau de `memory/RESULTS.md`.
   - `id` = `R` + numéro suivant ; `commit` = `git rev-parse --short HEAD` ; `note` : ce qui distingue cet essai.
   - Format IC : `0.72 [0.61–0.82]`.
   - Ne jamais modifier une ligne existante ; corriger par une nouvelle ligne qui annule l'ancienne.
   - Consigner aussi les options écartées ou ratées : le jury note le travail autour du choix des modèles, et la carte des options (T14) se construit à partir de ce tableau.
   - Sauver les prédictions par coquillage dans `reports/preds/R##.csv` (`id_ind, niveau, vrai, predit, proba_max`) : comparaisons appariées (T13) sans rien recalculer.
5. **Figures** utiles au pitch : `reports/figures/<id>_<description>.png`.
6. Commit tout de suite, ligne de RESULTS et `reports/preds/R##.csv` ensemble (`[<rôle>] R## <résumé>`), `git pull --rebase`, push : les autres Claude comparent sur ces chiffres.
