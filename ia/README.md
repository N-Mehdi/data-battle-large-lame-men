# Comment nous avons utilisé l'IA

Un assistant IA (Claude) a codé, lancé les calculs et consigné chaque essai. Il était tenu par des règles que nous
avons écrites dans des fichiers, et tout ce qu'il a fait est resté lisible dans des registres versionnés.
Les règles et les choix sont les nôtres ; l'IA a multiplié les essais.

## Le dispositif

| Pièce | Fichier | Rôle |
| --- | --- | --- |
| Consignes | [`CLAUDE.md`](CLAUDE.md) | règles non négociables : évaluer par coquillage, toujours un intervalle, aucun chiffre hors du registre |
| Consignes | [`skills/`](skills/) | trois procédures : démarrer une session, mettre les descriptions en cache, évaluer et consigner |
| Consignes | [`memory/MISSION-NUIT.md`](memory/MISSION-NUIT.md) | cadre d'une nuit de calcul autonome |
| Registre | [`memory/TASKS.md`](memory/TASKS.md) | 68 tâches suivies |
| Registre | [`memory/DECISIONS.md`](memory/DECISIONS.md) | chaque choix, avec les options comparées ; le critère de lecture est écrit avant le calcul (lignes « AVANT ») |
| Registre | [`memory/RESULTS.md`](memory/RESULTS.md) | 1 031 lignes de résultats, une par essai, écrites par le juge commun |
| Registre | [`HISTORIQUE.md`](HISTORIQUE.md) | le récit : étapes, problèmes, solutions, ce qui a guidé les choix |
| Contexte | [`memory/CONTEXT.md`](memory/CONTEXT.md), [`memory/agents/`](memory/agents/) | faits stables sur le sujet, notes par rôle |

Le dispositif était prévu pour trois sessions d'assistant (rôles `data-juge`, `micro`, `macro`) ; il a été tenu par une
seule, qui portait les trois rôles.

## Les trois garde-fous

1. **Le juge commun.** Tout score passe par le même code (`src/nacre/eval/`) : par coquillage, sur un lot jamais vu,
   avec un intervalle. L'assistant ne peut pas annoncer un chiffre qui n'en sort pas.
2. **Le critère avant le calcul.** Avant un essai, la règle de lecture est écrite dans `DECISIONS.md` : ce qu'on
   attend, et ce qui fera garder ou abandonner la piste. Le résultat est lu avec cette règle, pas l'inverse.
3. **Un registre qu'on ne retouche pas.** Les lignes de `RESULTS.md` sont ajoutées, jamais modifiées : les essais
   écartés y restent.

## Ce qui est de nous

- Les règles ci-dessus, et leurs corrections en cours de route.
- Les décisions : chaque ligne « Décision de l'équipe » de `DECISIONS.md`.
- La règle d'arrêt de la réponse : une garantie de 90 % à la classe, puis de 75 % aux rangs suivants.

## Lire ces fichiers aujourd'hui

- Ils sont repris tels quels du dépôt de travail de l'équipe, où ils étaient à la racine : un chemin comme
  `memory/RESULTS.md`, `reports/…` ou `scripts/onyxia.sh` y renvoie à ce dépôt d'origine, pas à celui-ci.
- L'historique git qui montre l'ajout ligne à ligne des registres (371 commits, préfixés par rôle) est dans ce dépôt
  d'origine. Ici, les fichiers arrivent en un seul bloc.
- Les lignes du dimanche 6 décembre (modèle livré à 28 coquillages, retrait de la catégorie « taxon_rare »,
  interface) ont été ajoutées après coup à `DECISIONS.md` et `HISTORIQUE.md`, à la fin d'une session locale ; elles
  le disent. Rien n'a été ajouté à `RESULTS.md` ni à `TASKS.md`.
- `CLAUDE.md` décrit l'organisation pendant le hackathon (Onyxia, commits fréquents) : c'est une pièce du dossier,
  pas une consigne pour ce dépôt.
