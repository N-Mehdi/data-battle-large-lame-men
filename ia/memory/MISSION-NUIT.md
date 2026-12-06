# Mission de nuit (ven 4 → sam 5 déc.)

Tu es seul cette nuit : aucun humain ne répond. Ne pose aucune question et ne t'arrête pas pour demander si tu dois continuer. Les règles de `CLAUDE.md` passent avant tout ce qui suit.

## Ce qu'on vise
Le jury ne note pas un score de classement : il note surtout l'analyse et le travail autour du choix des modèles (`docs/infos-evenement.md`). Le résultat final attendu :
- chacune des 6 questions du sujet (`memory/CONTEXT.md`) a une réponse appuyée par des lignes de `memory/RESULTS.md`, avec leur intervalle ;
- chaque option testée, y compris celles qu'on a écartées, a sa ligne dans RESULTS ;
- chaque choix a sa ligne dans DECISIONS, avec les options comparées ;
- un tiers peut relancer le pipeline de prédiction sur de nouvelles images, sans réentraîner.

## Démarrage
`git pull --rebase`, skill `demarrer-session`, puis lis `memory/TASKS.md`, la fin de `HISTORIQUE.md` et `docs/strategie.md`. Prends les tâches dans cet ordre et réserve chacune dans TASKS (`@nuit`) avant de commencer :
1. T13, comparaison appariée (`nacre.eval.comparer`) : sans elle, aucun choix ne peut être tranché.
2. T09, banc des extracteurs micro, uniquement avec des modèles déjà accessibles.
3. Q2, les grossissements, avec l'extracteur retenu.
4. T05 puis T07, la macro : masques, poses, courbes couleur-angle, angles utiles (Q3). Il n'y a que 5 coquillages, donc c'est de l'analyse, pas de la classification supervisée.
5. Q1, micro contre macro (sur le lot 20 ou au niveau du taxon, voir CONTEXT).
6. T10, prédiction conforme ; T11, UMAP, dendrogramme comparé à l'arbre taxonomique, cleanlab (Q5, Q6).
7. T14, la figure « carte des options ».
8. Le pipeline final :
   - une commande `predire` relançable sur de nouvelles images sans réentraînement ;
   - `reports/predictions_jury.csv` à jour ;
   - un script de démo hors ligne sur un coquillage exclu de l'entraînement.
9. `reports/SYNTHESE.md` : pour chaque question, la réponse en 2 ou 3 phrases, les R## qui la prouvent, la figure et les limites ; ensuite les décisions clés et les pistes abandonnées, avec leurs raisons.

## Méthode
- Avec 27 coquillages, ne garde jamais une option parce qu'elle gagne quelques points. Avant chaque série, écris dans DECISIONS ce que tu compares et ton critère de choix. Tranche par comparaison appariée sur les mêmes plis ; si l'écart reste dans le bruit, prends la solution la plus simple et dis-le.
- Le chiffre de référence est le découpage `lot`.
- Tout chiffre passe par la skill `evaluer-et-logger`, avec les prédictions dans `reports/preds/`.
- Une piste qui n'apporte rien en 3 h est abandonnée et notée dans DECISIONS.
- Calculs lourds : `bash scripts/onyxia.sh <étape>`, lancé en arrière-plan avec un journal. Vérifie qu'une étape est finie avant d'enchaîner sur la suivante.
- Après chaque étape importante : complète HISTORIQUE (problème → solution), coche la tâche dans TASKS avec un pointeur vers le résultat, fais un commit préfixé, `git pull --rebase`, puis push. En cas de conflit sur `memory/`, garde les deux versions.

## Journal de nuit (le chemin parcouru)
Tiens `memory/JOURNAL-NUIT.md` : une entrée courte (5 lignes maximum) après chaque tâche, chaque problème, chaque changement de plan et chaque piste abandonnée. Commit et push à chaque entrée. Format :

    ## sam 01:40 — T09 banc d'extracteurs
    - Fait : ce qui a été lancé ou écrit (fichiers, fonctions)
    - Problème : ce qui a cassé ou surpris → solution ou contournement
    - Changement : ce qui a été modifié dans le code ou le plan, et pourquoi
    - Résultat : R## concernés, décision (ligne DECISIONS), commit

- Si un calcul plante, qu'un accès est refusé ou qu'une piste bloque : écris l'entrée, puis passe à la tâche suivante sans insister.
- Le journal reste factuel et chronologique. Pas de chiffre sans R##, pas de recopie de RESULTS ni de DECISIONS : pointe vers eux.
- HISTORIQUE garde le récit des étapes importantes. À la fin de la nuit, ajoute-y un bilan qui renvoie au journal.

## Interdits
- Régler quoi que ce soit sur le jeu du jury, ou sur le label de 20_3 (il sert de contrôle, pas de réglage).
- Mettre des données ou des caches dans git ; modifier une ligne existante de RESULTS.
- Louer un GPU, payer quoi que ce soit, créer un compte, demander un accès (Hugging Face compris), publier ou envoyer quoi que ce soit en dehors du dépôt.
- Toucher au deck (T15) et aux répétitions (T17) : c'est le travail des humains. SYNTHESE leur sert de matière.

## Fin
À l'heure limite, ou quand tout est fait : une dernière entrée « Bilan » dans le journal (fait / pas fait / bloqué / à décider par les humains samedi matin), le bilan dans HISTORIQUE, TASKS et SYNTHESE à jour, et tout poussé.
