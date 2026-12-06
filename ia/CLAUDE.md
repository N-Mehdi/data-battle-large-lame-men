# Data Challenge IA Pau 2026 — sujet Nacre (ETIS / INP)

Identifier l'origine biologique de nacres à partir d'images micro (3 grossissements) et macro (10 angles d'éclairage).
Équipe : 3 humains + 1 Claude (session unique depuis le 4 déc.). Pré-jury dimanche 6 déc. 16 h, finale 18 h. Pitch 10 min + 5 min de questions.

## Démarrage (30 s)

`git pull --rebase`, puis lis `memory/TASKS.md` et la fin de `HISTORIQUE.md`. Lis le reste de `memory/` ou `docs/` seulement si ta tâche en a besoin.

**Session unique (décision du 4 déc.) :** un seul Claude tient les trois rôles ci-dessous. Les rôles ne servent plus qu'à ranger le code et à préfixer les commits ; la règle « ne modifie pas le code d'un autre rôle » ne s'applique plus.

**Historique :** `HISTORIQUE.md` raconte les étapes, les problèmes et leurs solutions, et ce qui a guidé les choix. Le compléter à chaque étape importante (ajout en fin de fichier).

## Les 3 rôles

| Rôle | Périmètre de code | Fichier mémoire |
| --- | --- | --- |
| `data-juge` | `src/nacre/data/`, `src/nacre/eval/`, `src/nacre/taxo/` : chargement, découpages groupés, juge commun, repli hiérarchique, conforme, WoRMS, cleanlab, UMAP | `memory/agents/data-juge.md` |
| `micro` | `src/nacre/micro/` : tuiles, features DINO/texture, grossissements, cartes d'attention | `memory/agents/micro.md` |
| `macro` | `src/nacre/macro/` : masques, poses, courbes couleur-angle, sélection d'angles, animation d'iridescence | `memory/agents/macro.md` |

Calculs lourds : sur Onyxia (`scripts/onyxia.sh <étape>`), qui pousse lui-même les lignes de RESULTS.

## Règles non négociables

- **Évaluer par coquillage, jamais par image.** Identifiant = `(lot, individu)`. Tout score passe par le juge commun (`src/nacre/eval/`) et la skill `evaluer-et-logger`. Un chiffre qui n'est pas dans `memory/RESULTS.md` n'existe pas.
- Toujours un intervalle (bootstrap sur les individus). Balanced accuracy + F1 macro.
- Pas de réglage d'hyperparamètres sur les folds de test. Pas de fine-tuning de bout en bout avant d'avoir une baseline.
- Features en cache, calculées une fois (skill `cache-features`). Jamais de données ni de cache dans git.
- Une piste qui n'améliore pas le juge en 3 h est abandonnée et notée dans DECISIONS.
- Le jury note l'analyse du choix des modèles (critères : `docs/infos-evenement.md`) : chaque option testée, même écartée, a sa ligne dans RESULTS ; chaque choix a sa ligne dans DECISIONS avec les options comparées.
- Gel des expériences dimanche 6 déc. à 10 h (corrigé par l'équipe le 5 déc. ; cette ligne disait « samedi 19 h ») : après, seulement corrections, figures, pitch.
- Jeu du jury (précisé par l'équipe le 5 déc.) : il peut servir, étiquette de 20_3 comprise ; les organisateurs le savent et la note ne porte pas sur ce jeu. Il n'a pas d'étiquettes, sauf 20_3. Tout usage est écrit avant dans DECISIONS, et les chiffres du juge restent ceux des coquillages étiquetés.

## Mémoire partagée (légère)

- `memory/TASKS.md` : mets `@rôle` sur la tâche que tu prends, pour éviter les doublons.
- `memory/RESULTS.md` : chaque chiffre officiel, une ligne ajoutée en fin de tableau (skill `evaluer-et-logger`).
- `memory/DECISIONS.md` : une ligne quand un choix engage les autres (extracteur retenu, piste abandonnée).
- `memory/agents/<rôle>.md` : optionnel, notes utiles aux autres (fonctions à appeler, pièges, chemins des caches).
- `memory/CONTEXT.md` : faits stables sur le sujet.

Ne recopie pas un fichier dans un autre : pointe vers lui.

## Git

- Travail sur `main`, petits commits, `git pull --rebase` avant chaque push.
- Préfixe de commit : `[data-juge]`, `[micro]`, `[macro]`, `[memoire]`.
- Pousse souvent. Conflit sur un fichier `memory/` : garder les deux versions (ce sont des ajouts).

## Arborescence

```
data/        données brutes (non versionnées) : DataChallenge_Nacre/dataset_{etudiants,jury}/{micro,macro} + CSV (sur Onyxia : ~/work/donnees)
cache/       features calculées (non versionnées)
src/nacre/   code par rôle (voir tableau)
notebooks/   exploration, préfixe <rôle>_
reports/     figures finales et chiffres pour le pitch
memory/      mémoire partagée entre les Claude
docs/        ressources de référence : stratégie, état de l'art, modèles, pistes par rôle, pitch, infos événement, sujet PDF
```

## Ressources (`docs/`)
Index : `docs/README.md`. Lis seulement le fichier utile à ta tâche ; commence par ta section de `docs/pistes-par-role.md`. Choix d'un extracteur : `docs/modeles.md`.

Stratégie complète, état de l'art et plan 48 h : copie du doc Claude dans `docs/archive/doc-claude-strategie-rev24.md` (le lien https://claude.ai/artifact/7YXbyVrLU7n4fswvWkrFcS ne s'ouvre que depuis l'ancien compte ou s'il a été partagé).
Nouveau compte Claude : `REPRISE-NOUVEAU-COMPTE.md` (connecteurs et accès à rebrancher).
