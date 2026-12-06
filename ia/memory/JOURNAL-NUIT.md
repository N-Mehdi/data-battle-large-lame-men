# Journal de nuit (ven 4 → sam 5 déc.)

Chemin parcouru pendant la mission `memory/MISSION-NUIT.md`. Une entrée par tâche, problème ou changement de plan.
Les chiffres sont dans `memory/RESULTS.md` (R##), les choix dans `memory/DECISIONS.md`, le récit dans `HISTORIQUE.md`. Heures de Paris.

## ven 18:40 — Démarrage : état trouvé
- Fait : `git pull --rebase`, lecture de TASKS, de la fin de HISTORIQUE (§7, §8) et de la mission.
- Constat : les étapes 1 (T13), 3 (Q2), 4 (macro), 6 (T10, T11 hors cleanlab) et 7 (T14) ont été faites vendredi après-midi par cette même session ; elles sont vérifiées et pointées ci-dessous, pas refaites.
- Changement : la nuit sert à finir T09 (deux extracteurs encore en calcul), le pipeline final, trois analyses manquantes (T20, T21, cleanlab) et SYNTHESE.

## ven 18:40 — T13 comparaison appariée (vérifiée)
- Fait : `nacre.eval.comparer` et `python -m nacre.eval.comparaisons` → `reports/comparaisons.csv`, chaque option contre la référence R53–R56 sur les mêmes coquillages.
- Résultat : seuls écarts nets, tous défavorables aux options : 5-ppv (R131, R159) et des descripteurs de texture (R363–R405, liste dans HISTORIQUE §8). Décision : DECISIONS « Critère de choix entre options » et « Référence gardée ». Commits 0ccc44e, dccf80a.

## ven 18:40 — T09 banc d'extracteurs (en cours)
- Fait : texture sans réseau (R359–R406), DINOv2-S (R407–R442), sonde de confondants (R348–R358).
- Problème : la file `scripts/file5.sh` attendait la fin de toutes les extractions avant le premier banc → remplacée par `scripts/file6.sh` (bancs des caches prêts d'abord), file5 arrêtée. Commit 6fc3907.
- Reste : BioCLIP 2 et DINOv2-L, extraction en cours sur Onyxia (CPU partagé), bancs et fusion enchaînés par file6. DINOv3 non fait : il faut un jeton Hugging Face (interdit cette nuit).

## ven 18:40 — Q2 grossissements (vérifiée)
- Fait : chaque grossissement seul, les trois ensemble, concaténés (R41–R60), puis choix du grossissement par validation imbriquée (R326–R347, `reports/choix_grossissement*.jsonl`).
- Résultat : pas d'écart net entre grossissements ; décision DECISIONS « Question 2 ». Commits 64ac05d, 9834794.

## ven 18:40 — T05, T07, T12 macro et Q1 (vérifiées)
- Fait : fusion des poses, masque, couleur par angle, indice d'iridescence, GIF (`src/nacre/macro/couleur_angle.py`, `reports/macro_couleur_angle.csv`) ; règle micro + macro (`src/nacre/taxo/reponse.py`, `reports/reponse_jury.csv`).
- Problème : 5 coquillages = 5 taxons, aucun score supervisé possible → T07 traité en analyse, sans ligne RESULTS ; 6 images de 20_3 illisibles dans le zip (ignorées).
- Résultat : décisions DECISIONS « Macro traitée par descripteurs physiques » et « Fusion micro + macro par règle ». Commits 05c6913, aed4880.

## ven 18:40 — T10 conforme, T11 sans étiquettes, T14 carte des options (vérifiées)
- Fait : `src/nacre/eval/conforme.py` → `reports/abstention*.csv` (calibrage sur R54, R56, R75, R77) ; dendrogramme, ACP, ARI/NMI → `reports/nonsupervise.csv` ; `reports/figures/carte_options_{classe,ordre}.png` régénérées avec R1–R442.
- Résultat : décisions DECISIONS « Abstention par prédiction conforme » et « Question 5 ». Commits 92c4611, 0ccc44e, dccf80a.

## ven 18:40 — Pipeline final (étape 8)
- Fait : `src/nacre/taxo/pipeline.py` (`entrainer`, `predire`), étapes `modele` et `identifier` de `scripts/onyxia.sh`, modèle `modeles/nacre_micro.joblib`.
- Résultat : le jeu du jury reprédit avec le modèle sauvé donne des fichiers identiques aux précédents ; un dossier d'images sans tableau (`--dossier`) est traité sans réentraîner. Commits 500d224, 551cc18, 366773e.
- Surprise : avec 2 zones seulement de 20_6, la classe change alors que l'ordre reste → d'où T21 (nombre de zones) cette nuit.

## ven 18:45 — T11 cleanlab → « confident learning » sans installation
- Fait : `src/nacre/eval/douteux.py` sur les probabilités hors-pli de R53–R56, R74–R77 → `reports/etiquettes_douteuses.csv`.
- Problème : première version faussée (un taxon tenu dans un seul lot a un seuil nul quand son lot est retiré) → seuls les coquillages évalués par le juge sont examinés.
- Résultat : aucune étiquette douteuse ; les erreurs du modèle (10_1, 11_4, 4_3, 4_4, 20_4) restent sous le seuil du taxon préféré. Cohérent avec les organisateurs (étiquettes fiables). Décision : DECISIONS « T11, cleanlab remplacé ».

## ven 18:45 — Changement de plan : deck non touché cette nuit
- La mission interdit de toucher au deck (T15). Les bancs BioCLIP 2 et DINOv2-L iront dans RESULTS, SYNTHESE et HISTORIQUE ; la mise à jour de la diapo « Choix » est laissée aux humains (bilan).

## ven 18:50 — T20 protocoles de réflectance réduits (Q3)
- Fait : `src/nacre/macro/protocole.py` (étape `macro-protocole`) : 10 jeux d'angles × 4 traitements des poses + les 9 pas de 10°, indice d'iridescence recalculé avec les seules images du protocole → `reports/macro_protocoles.csv`, `reports/figures/macro_protocoles.png`.
- Contrôle : le protocole complet redonne exactement les indices de `reports/macro_couleur_angle.csv` (la refonte de `couleur_angle.py` n'a rien changé).
- Problème : première figure illisible (légende sur les points, axe en notation scientifique) → figure refaite en local à partir du CSV (`--figure-seule`).
- Résultat : analyse sur 6 coquillages, sans ligne RESULTS ; critère écrit avant (DECISIONS, ven 18h40) ; lecture dans SYNTHESE §3. Commits 29b8841, cecf8fb.

## ven 18:50 — T07 baseline macro par angle via le juge
- Fait : `src/nacre/macro/baseline.py` (étape `macro-baseline`) : descripteurs couleur-angle par angle, tous angles, concaténés, indice seul ; classe, un coquillage retiré, `min_ind=2`.
- Résultat : R467–R479, tous non concluants (5 coquillages), comme attendu : la macro reste une analyse. Commit 599e69f.
- Changement : `nacre.eval.comparaisons` ne compare plus que les lignes micro (les 5 coquillages macro ne sont pas ceux de la référence).

## ven 18:55 — T21 nombre de zones par coquillage (Q6)
- Fait : `--exp zones` (`src/nacre/micro/experiences.py`) : référence réentraînée et testée avec 1, 2, 3 ou 5 zones tirées au hasard, 3 tirages, par lot → R443–R466 ; figure `reports/figures/robustesse_zones.png`.
- Problème : les notes de ces lignes contiennent « par coquillage », que deux filtres prenaient pour l'agrégation par coquillage (R84–R107) → filtres resserrés sur « une ligne par coquillage » (`comparaisons.py`, `figures.py`), comparaisons relancées.
- Résultat : lecture dans SYNTHESE §6 ; critère écrit avant (DECISIONS, ven 18h40). Commit b9f11b2.

## ven 19:00 — T09 BioCLIP 2, et file6 → file7
- Problème : `file6` attendait la fin de l'extraction DINOv2-L pour lancer le banc BioCLIP 2, dont le cache était prêt → `scripts/file7.sh` : banc BioCLIP 2 tout de suite, DINOv2-L, fusion et sauvegarde après `FILE3_FINIE` ; file6 arrêtée avant, pour qu'un seul processus écrive dans RESULTS.
- Résultat : R480–R503, aucun écart net avec la référence ; décision DECISIONS « BioCLIP 2 (R480–R503) ». Commit 6a8d7b4.
- Reste : DINOv2-L en extraction (CPU partagé, charge 48), puis son banc et la fusion `--sans-base --avec …`.

## ven 19:00 — T13 relancée, T14 régénérée
- Fait : `python -m nacre.eval.comparaisons` et `python -m nacre.eval.figures` sur R1–R503 → `reports/comparaisons.csv`, `reports/figures/carte_options_*.png`, `robustesse_zones.png`, `diapo_comparaisons.png` ; démo locale reconstruite (`reports/demo/index.html`).
- Problème : noms d'options coupés dans la carte (lignes macro, plus longues) → figure enregistrée avec ses marges calculées ; l'axe de `diapo_comparaisons.png` coupait l'intervalle le plus bas → borne calculée.
- Résultat : toujours aucune option meilleure que la référence ; décisions DECISIONS du ven 19h (zones, protocoles macro, T07, BioCLIP 2).

## ven 19:05 — Pipeline final : prédiction du jury relancée, démo hors ligne (étape 8)
- Fait : `bash scripts/onyxia.sh identifier` puis `bash scripts/onyxia.sh demo 20_6` (nouvelle étape, sans accès réseau) avec le modèle sauvé ; journaux `reports/journaux/1204-1800_identifier.log` et `1204-1800_demo.log`.
- Changement : `reports/predictions_jury.csv` commence par `reponse_finale`, `niveau_final`, `effet_macro` ; l'ancienne colonne `reponse` (seuils d'arrêt) devient `reponse_seuils`. `reports/reponse_jury.csv` et les probabilités sont inchangés.
- Résultat : aucune erreur ; commits 6e9c0dc, 85b1e88, 22b3c1c.

## ven 19:05 — SYNTHESE (étape 9) et HISTORIQUE §9
- Fait : `reports/SYNTHESE.md` (six réponses avec leurs R##, décisions clés, pistes abandonnées, commandes pour relancer, réponses rendues au jury, points fragiles) ; `HISTORIQUE.md` §9.
- Reste : y ajouter DINOv2-L et la fusion quand `file7` aura fini.

## ven 19:15 — T22 courbe d'apprentissage (question 6, ajout)
- Fait : le juge accepte `part_train` (ne garde qu'une part des lots d'entraînement de chaque pli, test inchangé, testé) ; `--exp apprentissage` sur Onyxia → R504–R521 ; figure `reports/figures/courbe_apprentissage.png` ; comparaisons relancées.
- Changement : analyse ajoutée pendant l'extraction de DINOv2-L, critère écrit avant (DECISIONS, ven 19h05).
- Résultat : pas de plateau, lecture dans SYNTHESE §6 ; décision DECISIONS du ven 19h15.

## ven 19:20 — T09 DINOv2-L : téléchargement figé, file3 et file7 → file8
- Problème : le processus d'extraction tournait depuis 24 min sans calculer ; le modèle (1,2 Go) était figé à 64 Mo, journal du transfert « xet » de Hugging Face : « connection struggling ».
- Changement : file3 et file7 arrêtées ; `scripts/file8.sh` retélécharge en HTTP simple (`HF_HUB_DISABLE_XET=1`, délai de 20 min, trois essais), puis extraction, banc, fusion `--sans-base --avec …`, sauvegarde. Si le modèle ne vient pas, la fusion part sans lui.
- Reste : journal `~/work/file8.log` sur Onyxia ; commit 8992a94.

## ven 20:25 — T09 clos : DINOv2-L et fusions
- Fait : `file8` est allée au bout (téléchargement en HTTP simple réussi au premier essai, extraction en 55 min, banc, fusions, sauvegarde S3) → R522–R557 (DINOv2-L), R558–R683 (référence + une seconde description, précoce et tardive) ; comparaisons, carte des options, figures et démo locale régénérées.
- Résultat : aucun écart net avec la référence ; décision DECISIONS du ven 20h25 ; SYNTHESE §6 et « Pistes abandonnées » à jour.
- Reste : DINOv3, non testé (jeton Hugging Face à poser par un humain).

## ven 20:30 — Prédiction finale relancée
- Fait : `bash scripts/onyxia.sh identifier` puis `demo 20_6` sur Onyxia, avec le modèle sauvé, après la fin de `file8` ; journaux `reports/journaux/1204-1923_identifier.log` et `1204-1923_demo.log`.
- Résultat : aucune erreur ; `reports/predictions_jury.csv` et `reports/reponse_jury.csv` identiques à ceux de 19 h (seuls les journaux changent). Commits b48b769, 2621e64.

## ven 20:35 — Bilan
- Fait : T13, T09 (clos), T05, T07, T10, T11, T12, T14, T18 à T22 ; les six questions ont leur réponse, leurs R## et leurs limites dans `reports/SYNTHESE.md` ; chaque série a sa ligne « AVANT de lancer » et sa ligne de résultat dans DECISIONS ; pipeline final relançable sans réentraîner (modèle dans `modeles/`, étapes `identifier` et `demo`) ; HISTORIQUE §9, carnets et TASKS à jour ; tout est poussé. Mission finie avant l'heure limite : rien ne tourne plus sur Onyxia, caches sauvés sur S3.
- Pas fait : DINOv3 (jeton Hugging Face, accès interdit par la mission) ; UMAP et cleanlab en tant que paquets (remplacés par l'ACP, le dendrogramme et le principe recodé) ; mesure réelle de l'énergie ; T15, T16 (vidéo), T17 : travail des humains.
- Bloqué : rien. Le deck et la démo publiés n'ont pas été touchés (interdit) : leurs chiffres datent de vendredi 18 h, le dépôt est en avance sur eux.
- À décider par les humains samedi matin : (1) reprendre la diapo « Choix du modèle » avec les comptes de SYNTHESE §6 et republier deck et démo, ou le demander à Claude ; (2) dire ou non dans le pitch les consignes d'acquisition tirées des questions 3 et 6 (deux angles, pose courte, au moins trois zones, surtout davantage de lots) ; (3) garder DINOv2-B comme modèle rendu (recommandé : aucun écart net avec les autres) ; (4) poser un jeton Hugging Face si l'on veut DINOv3 avant le gel de samedi 19 h ; (5) nom de l'équipe en couverture, signalement des six fichiers illisibles de 20_3, questions aux organisateurs sur Anomia / Veneridae et Pteriida / Ostreida ; (6) répétitions et vidéo de secours.

## ven 20:35 — Après le bilan : deck et démo republiés (demande de l'équipe)
- Fait : à la demande explicite d'un membre de l'équipe (réponse « Oui, mets à jour » dans la session), diapo « Choix du modèle » reprise avec les comptes de SYNTHESE §6 (`reports/diapo/project/slides/choix.html`, figure `diapo_comparaisons.png` renvoyée), notes de l'orateur et `reports/diapo/PITCH.md` régénérés (`scripts/diapo_typo.py`), ligne « Pourquoi DINOv2-B » corrigée et ligne « Qu'est-ce qui limite vos scores » ajoutée dans `reports/diapo/pitch_questions.md` ; deck et démo republiés, toujours privés.
- Changement : lève le point « Bloqué » et le point (1) « À décider » du bilan ; les autres diapos ne sont pas touchées, la durée du pitch ne change pas.

## ven 21:00 – 22:20 — Seconde partie de nuit : exploration, pistes, annexes
- Demande (membre de l'équipe, dans la session) : continuer toute la nuit, améliorer le modèle, trouver des chemins à explorer, ajouter de jolies figures d'exploration avec une direction artistique nacrée. Lève l'interdit « ne pas toucher au deck » pour ces ajouts.
- Fait : `nacre.micro.pistes` (classifieurs à colonnes auxiliaires) et variantes d'extraction (couches, prétraitements, ConvNeXt V2) ; file 9 lancée sur Onyxia (R684 à R753 rendues à 22 h 15) ; `nacre.eval.exploration` (tables sur Onyxia) et `nacre.eval.figures_explo` (huit figures) ; `nacre.eval.figures_nuit` (erreurs, couches, forêt des pistes) ; onze diapos d'annexe hors minutage dans le deck (`scripts/diapo_annexe.py`), pitch inchangé (9 min 10).
- Résultat : aucune piste ne dépasse la référence ; les mêmes coquillages restent faux ; les erreurs suivent le nombre de lots restants du même ordre.
- En cours : file 9 (robustesse, gris, ConvNeXt V2, symétries D4) puis file 10 (`scripts/file10.sh` : copies assombries et floutées à l'entraînement, recentrage par lot, netteté égalisée, couches réunies), qui attend seule la fin de la file 9.

## ven 22:20 – 22:55 — La prise de vue dans la description : une erreur expliquée
- Idée : la sonde de confondants (R355) disait que quatre statistiques de l'image font 0,85 à l'ordre. Question inverse : que reste-t-il à la description du réseau quand on lui retire ce que ces statistiques prédisent ? Et, pour le lot 20 (le moins net), que se passe-t-il si l'on ne retire que la netteté ?
- Fait : `nacre.micro.pistes --exp confondants confondants-detail nettes` (R754–R785), lancées par `scripts/file11.sh` pendant que la file 9 extrait ; `nacre.taxo.stabilite --nettete` (contrôle sur le jury, prédiction écrite avant dans DECISIONS) ; figures `nuit_pistes_prise_de_vue.png`, `nuit_flou.png` (troisième panneau en attente de la file 9), `nuit_mise_au_point.png` ; deux annexes de plus dans le deck (version 1796421136-40e9) ; SYNTHESE et HISTORIQUE §10.
- Résultat : sans luminosité ni contraste, classe 0,73 et ordre 0,70 (une part du signal passe par là, indémêlable avec 13 lots) ; sans la netteté, ordre 0,90 : 20_4 corrigé, seuls les coquillages du lot 20 bougent. Témoin 20_3 : probabilité « ormeau » 0,93 → 0,69, reste lu ormeau. Choisir les tuiles nettes ne change rien.
- Décision : référence et réponses rendues inchangées (un coquillage d'écart, pas net ; pas de réglage sur le jury).
- En cours : file 9 à l'extraction « teinte » (22 h 51), puis « flou », robustesse vers 23 h 20 ; file 10 derrière l'étape 6.


## ven 22:55 – sam 00:00 — Robustesse, modèle durci, seuils, gris : trois fragilités mesurées, un remède
- Idée : après « le flou est lu comme un ormeau », demander au modèle ce qu'il fait quand le microscope est réglé autrement, puis chercher d'où vient chaque fragilité dans les données elles-mêmes.
- Fait : robustesse (R786–R801), modèle durci (R802–R841, écarts appariés `reports/durci_comparaisons.csv`), pipeline complet durci à part (`modeles/nacre_micro_durci.joblib`, `reports/predictions_jury_durci.csv`), sensibilité des réponses au calibrage (`nacre.taxo.seuils`, `reports/stabilite_seuils.csv`), bancs gris et gris normalisé de la file 9 (R842–R857) ; figures `nuit_durci.png`, `nuit_exposition.png`, `nuit_seuil.png`, `explo_empreintes.png`, forêt `nuit_pistes_microscope.png` ; annexes du deck : durci, exposition, seuil, empreintes (version 1796424720-a465, privé) ; files 12 (`dose`) et 13 (`norme`) en attente derrière la file 10.
- Résultats : (1) ordre 0,49 sur images éclaircies × 1,3 ; le modèle durci remonte à 0,79, écart apparié +0,30 [+0,11 ; +0,50], net, sans perte sur les images d'origine. (2) Cause lue dans les données : sept images éclaircies sur dix sortent de la plage de luminosité du jeu, moins d'une assombrie sur cent. (3) Pipeline durci : quatre réponses finales sur cinq identiques ; 16_1 descend à Pinctada parce que le seuil conforme de l'ordre passe de 0,14 à 0,26 (un coquillage de calibrage change de rang). (4) Règle d'arrêt rejouée 2 000 fois : 16_1 « Bivalve » dans 60 % des tirages, les quatre autres réponses dans 98,9 % ou plus. (5) Tuiles en gris, puis en gris à lumière et contraste fixés : scores de la référence, mêmes erreurs d'ordre.
- Décisions : référence, pipeline rendu et réponses inchangés (règles écrites avant chaque essai) ; modèle durci recommandé pour un atelier où l'exposition n'est pas tenue ; profondeur de la réponse 16_1 dite fragile.
- En cours (sam 00:00) : file 9 à l'extraction ConvNeXt V2, puis symétries D4 ; file 10 (recentrage, netteté égalisée, couches réunies) ; file 12 (courbe d'exposition × 0,5, × 1,15, × 1,5) ; file 13 (gris normalisé sur images surexposées).


## sam 00:00 – 00:30 — Fin des files 9 (ConvNeXt) et 10, le mur des essais, lot ou taxon
- Idée : pendant les extractions, relire ce qu'on a déjà (863 prédictions enregistrées par le juge) au lieu d'ajouter un essai : quels coquillages sont faux, et pour combien d'essais ?
- Fait : `fig_mur` et `fig_lot_taxon` dans `nacre.eval.figures_nuit` (aucun calcul nouveau, lecture de `reports/preds`) ; résultats de la file 9 (ConvNeXt V2, R864–R887) et de la file 10 (recentrage R888–R891, netteté égalisée R892–R895, couches réunies R896–R911) consignés dans DECISIONS et SYNTHESE ; comparaisons recalculées (798 puis relancées avec R911) ; forêts régénérées ; deck : annexes « mur des essais » et « lot ou taxon ? », diapo des pistes à jour (version 1796426720-4cc3, privé) ; question « lot plutôt que taxon ? » ajoutée à `pitch_questions.md`.
- Résultats : (1) à l'ordre, 4_4, 20_4 et 4_3 sont lus faux par 98 %, 96 % et 89 % des 193 essais par lot ; les autres par 3 % en médiane. (2) ConvNeXt V2, réseau convolutif d'une autre famille : 0,85 à l'ordre, exactement les trois mêmes erreurs. (3) Recentrer chaque lot sur sa moyenne ramène au hasard (0,47 / 0,33) : le signal est entre les lots. (4) Contrôle inverse trouvé dans les prédictions : le lot 20, seul lot qui mêle les classes, est lu sans erreur à la classe quand il est tenu à l'écart ; à l'ordre le même contrôle ne passe pas (20_4). (5) Netteté égalisée par un flou identique : rien ne bouge, 20_4 reste lu ormeau ; l'explication par la mise au point redevient une hypothèse. (6) Couches réunies : aucun gain.
- Décisions : référence inchangée ; recentrage, couches réunies, ConvNeXt abandonnés comme pistes d'amélioration, gardés comme preuves du plafond ; la diapo « netteté » reste en annexe avec sa réserve.
- En cours (sam 00:30) : file 12 extrait les gains × 0,5, × 1,15, × 1,5 en même temps que la file 9 extrait les symétries D4 (lent : résultats vers 3 h–4 h) ; file 13 derrière.


## sam 00:30 – 00:50 — Trois figures d'exploration sans calcul nouveau, une file pour trancher la netteté
- Idée : les deux extractions simultanées se ralentissaient d'un facteur trois ; mieux vaut finir d'abord ce qui a une règle de lecture écrite (dose, norme, netteté égalisée) et relire entre-temps ce qui est déjà enregistré.
- Fait : extraction D4 mise en pause (reprise automatique après la file 14) ; file 14 créée : `pre_netegale` (flou adaptatif qui ramène chaque tuile à la netteté du lot le moins net, testé dans `tests/micro/test_pistes.py`), prédictions écrites avant (DECISIONS) ; `nacre.eval.ecarts_exposition` (écarts appariés de la courbe d'exposition) ; figures `nuit_confusions.png` (où vont les lectures d'ordre sur tous les essais), `nuit_collier.png` (une perle par essai, rangée par score), `nuit_voisins.png` (les trois erreurs d'ordre à côté de leurs plus proches voisins), `nuit_consignes.png` (six consignes d'acquisition, chacune avec ses lignes de RESULTS) ; quatre annexes de plus au deck (45 diapos, version 1796427937-8690, privé).
- Résultats : (1) à l'ordre, 94 % des 193 essais par lot tombent dans l'intervalle de la référence, 6 au-dessus de son score, aucun écart apparié net ; la traîne basse est faite des essais à données réduites exprès. (2) Trois confusions font presque toutes les erreurs d'ordre : Trochida lu Lepetellida (20_4), Pteriida lu Veneroida (4_4), Pteriida lu Trochida (4_3). (3) Hors de son lot, chacun de ces trois coquillages a son plus proche voisin dans l'ordre lu (0,63 contre 0,26 ; 0,55 contre 0,39 ; 0,61 contre 0,08) : le classifieur suit la description.
- Décisions : aucune sur le modèle ; ces figures servent la question « pourquoi ce plafond ? ».
- En cours (sam 00:50) : file 12 extrait × 1,15 puis × 1,5 (résultats `dose` vers 1 h 15) ; file 13 (`norme`), file 14 (netteté égalisée), puis reprise de D4.


## sam 00:50 – 01:20 — Dispersion entre tuiles (rien), courbe d'exposition (le modèle durci tient)
- Idée : (1) sur la figure des voisins, les tuiles des coquillages faux semblaient plus hétérogènes : décrire une image par la moyenne ET l'écart-type de ses tuiles ; (2) lire la courbe d'exposition entière, avec la règle écrite vendredi soir (durci ≥ 0,69 à l'ordre à × 1,5).
- Fait : piste `dispersion` (`tuiles_dispersion`, test, intention dans DECISIONS avant le lancement, R912–R919, lancée pendant l'extraction de la file 12) ; résultats `dose` (R920–R931), écarts appariés (`reports/exposition_comparaisons.csv`), figure `nuit_dose.png` ; comparaisons recalculées (854, 45 nettes, aucune au-dessus de la référence) ; annexe « autre réseau, autres couches, autre lecture : même plafond » ; question « n'avez-vous pas réglé sur vos lots de test ? » dans `pitch_questions.md` ; carnet micro réécrit.
- Résultats : (1) moyenne + écart-type des tuiles : 0,93 / 0,85, exactement les erreurs de la référence ; l'écart-type seul fait 0,80 à l'ordre, il porte de l'information mais rien de nouveau. (2) Exposition, ordre par lot : le modèle d'origine tient jusqu'à × 0,5 côté sombre, perd dès × 1,15 côté clair (0,75), tombe à 0,49 à × 1,3 et au hasard à × 1,5 (0,33, tous les gastéropodes lus ormeaux). Le modèle durci reste à 0,85 jusqu'à × 1,15 puis 0,79 à × 1,3 et × 1,5 ; à × 1,5, écart apparié +0,46 [+0,28 ; +0,63], net. (3) Réserve : à la classe et à × 1,5 le durci fait quatre erreurs (0,87), dont trois du lot 4.
- Décisions : dispersion abandonnée ; la recommandation du modèle durci pour un atelier vaut aussi pour une surexposition franche (règle écrite avant, remplie) ; référence et rendu inchangés.
- En cours (sam 01:20) : file 13 (gris normalisé sur images surexposées, vers 1 h 45), file 14 (netteté égalisée, vers 2 h 10), puis reprise de D4 (vers 4 h 30).


## sam 01:20 – 01:55 — Le gris normalisé ne protège pas de la surexposition
- Idée : la description en gris à lumière et contraste refixés est insensible à un gain par construction ; si elle tenait sur des images surexposées, ce serait un remède plus simple que les copies (règle écrite vendredi : ordre ≥ 0,80 à × 1,3).
- Fait : résultats `norme` (R932–R935), écarts appariés ajoutés à `reports/exposition_comparaisons.csv`, figure `nuit_dose.png` complète (trois modèles, six gains), annexe « Exposition : le modèle durci tient jusqu'à × 1,5, les autres non », carte « exposition » des consignes, note de la diapo « durci » et réponse « microscope réglé autrement » corrigées (le gris normalisé n'y est plus présenté comme un remède) ; lecture des journaux d'Onyxia par requête directe, les captures d'écran du terminal ne répondant plus.
- Résultats : gris normalisé sur images éclaircies : ordre 0,59 à × 1,3 et 0,33 à × 1,5 ; classe 0,63 et 0,53, nettement pire que le modèle d'origine sur les mêmes images. Les erreurs vont toutes vers « gastéropode » et « ormeau », alors que lumière et contraste sont égalisés : ce qui est lu, c'est la texture perdue dans les zones saturées, pas la clarté (hypothèse, notée comme telle dans SYNTHESE).
- Décisions : gris normalisé non recommandé contre la surexposition ; seul le modèle durci protège (0,79 jusqu'à × 1,5). Référence et rendu inchangés.
- En cours (sam 01:55) : file 14 (netteté égalisée par flou adaptatif, verdict vers 2 h 10), puis reprise de D4.


## sam 02:40 – 03:00 — Netteté égalisée : l'hypothèse tombe ; deux lectures nouvelles de ce qui est déjà enregistré
- Idée : (1) lire le test décisif de l'hypothèse « mise au point » avec la règle écrite à 0 h 29 ; (2) relire les classifieurs par grossissement, coquillage par coquillage ; (3) poser la taxonomie en face de l'arbre que dessinent les images sans étiquette.
- Fait : résultat `netegale` (R936–R939) dans DECISIONS et SYNTHESE, figure `nuit_netegale.png` et annexe « Test décisif », diapo « netteté » retitrée (« Une piste pour 20·4 »), carte 4 des consignes, réponse « Quelles erreurs » des questions du jury ; analyse « avis » (`reports/avis_grossissements.csv`, figure `nuit_avis.png`, annexe) avec règle de réplication écrite avant, puis contrôle sur le jeu du jury (`stabilite --avis`, `reports/stabilite_jury_avis.csv`) ; planche « deux arbres » (`nuit_arbres.png`, annexe).
- Résultats : (1) à netteté égale, 20_4 reste lu ormeau à 0,85 : hypothèse abandonnée ; l'égalisation ne coûte presque rien (ordre 0,85, classe 0,89). (2) À la classe, la référence est juste sur les 24 coquillages où les trois grossissements sont d'accord, et ses deux erreurs sont dans les trois désaccords ; même sens sur deux autres descriptions (2 erreurs sur 66 contre 8 sur 15). À l'ordre le signal est faible : 20_4 et 4_4 sont unanimes et faux. Jury : cinq coquillages unanimes, aucune réponse modifiée. (3) Sans étiquette, les images regroupent en grande partie les ordres mais pas les classes ; les trois erreurs d'ordre y sont déjà rangées avec l'ordre que le modèle leur donne. Entre lots différents, le même ordre rapproche autant (0,35) que le même lot (0,36).
- Décisions : la consigne « même mise au point » devient une précaution ; le remède probable à 20_4 est d'acquérir d'autres coquillages de sa famille (seul *Calliostoma* du jeu). Le désaccord entre grossissements entre dans le deck comme signal d'abstention à éprouver, pas comme règle. Référence et rendu inchangés.
- En cours (sam 03:00) : extraction D4 sur Onyxia (fin vers 3 h 25, puis banc) ; calcul local de ce qu'il faudrait corriger pour qu'un gain soit net.


## sam 03:00 – 03:50 — Le critère mis à l'épreuve, un 1,00 qui n'est pas un gain, et d'où vient la variance
- Idée : (1) mesurer ce que notre critère peut voir, puis relire les essais avec un regard plus sensible (score de Brier) ; (2) lire les symétries (fin de la file 9) coquillage par coquillage avant de regarder le score ; (3) découper la variance de la description par étage (classe, ordre, lot, coquillage, image, tuile).
- Fait : `nacre.eval.puissance` et `nacre.eval.brier` (tables `reports/puissance_juge.csv`, `comparaisons_brier.csv`, annexes « critère » et « probabilités ») ; lecture des symétries (R940–R947), banc par grossissement (R948–R963) avec règle écrite avant, `reports/symetries_brier.csv`, figure `nuit_symetries.png` et annexe ; `nacre.eval.variance` lancé sur Onyxia (tables `reports/explo/variance.csv`, `similarite_grossissements.csv`, figure `nuit_variance.png`, annexe d'exploration) ; recomptage complet (963 résultats, 898 comparaisons, 51 écarts nets, tous défavorables) reporté sur la diapo « Choix du modèle », sa note, SYNTHESE et les questions ; collier, mur, confusions, Brier, pistes régénérés.
- Résultats : (1) il faut quatre coquillages changés dans le même sens pour qu'un écart soit net : aucune option ne pouvait être déclarée meilleure ; au Brier, aucune option meilleure aux deux niveaux. (2) Symétries : classe par lot 1,00, mais 10_1 passe de 0,47 à 0,51 et 11_4 de 0,46 à 0,56, la probabilité moyenne de la bonne classe reste à 0,80 ; refait dans cinq modes et deux niveaux, 4 écarts de Brier favorables sur 10, aucun net. (3) La taxonomie pèse 9 à 10 % de la variance d'une tuile, l'intérieur du coquillage plus de 80 % ; l'ordre dépasse le hasard, la classe non ; le lot dépasse le hasard à ×500 et ×1500, pas à ×200 (mon attente était fausse pour ces deux grossissements).
- Décisions : le 1,00 n'est pas présenté comme un gain, la piste des symétries s'arrête ; la diapo « Choix du modèle » dit la limite du critère ; troisième indice pour « commencer par le ×200 ». Référence et rendu inchangés.
- En cours (sam 03:50) : contrôle des réponses du jury avec symétries (Onyxia, fin vers 4 h), sans effet possible sur les réponses rendues.

## sam 03:50 – 04:10
- Contrôle T39 lu : avec les symétries, mêmes classes et mêmes ordres pour les cinq coquillages du jury ; 20_6 passe juste sous le seuil à l'ordre (0,72 → 0,69). Aucune réponse modifiée.
- Simulation « combien de coquillages pour trancher » : ×4 à la classe, ×3 à l'ordre pour une option parfaite ; figure `nuit_acquisition.png`, diapo d'annexe.
- « Combien d'images par coquillage » : neuf images stabilisent trois coquillages sur quatre ; figure `nuit_images.png`. Même tirage sur le jury (`nuit_images_jury.png`) : les cinq réponses tiennent à neuf images, 20_6 le plus partagé.
- Deck : 59 diapos (trois annexes de plus). Rien de nouveau dans RESULTS (R963).
- Suite : continuer l'exploration (chaque analyse avec sa ligne « AVANT »).

## sam 04:10 – 05:00, reprise 10:50 – 11:10
- Fil des essais (`nuit_fil.png`), quelles images votent le mieux (`nuit_quelles_images.png`), diagramme de fiabilité (`nuit_calibration.png`) : trois analyses descriptives, chacune avec sa ligne « AVANT », sa diapo d'annexe et sa section de SYNTHESE.
- Correction : au Brier, une option sur 190 est nettement meilleure aux deux niveaux (vote des images, R709 et R711, mêmes réponses), ce que le hasard donne. Les textes disent maintenant « aucune famille d'options ». La ligne du journal de 03:50 qui dit « aucune option » est à lire avec cette correction.
- La prudence du modèle vient de la moyenne des probabilités sur les images ; médiane et moyenne géométrique rendent l'ordre trop sûr (`nuit_reunion.png`, annexe). Règle gardée.
- Session interrompue d'un peu avant 5 h à 10 h 50 (limite d'usage). Deck : 63 diapos, 9 min 10 s inchangées. RESULTS : R963, rien de nouveau.
- Reste aux humains : relire la note de « Choix du modèle », décider de la bascule vers le modèle durci, répéter. Gel des expériences à 19 h.

## sam 11:10 – 14:00
- Trois approches d'une autre structure, règle écrite avant (DECISIONS 11h14) : second ordre (R964–R975), épisodes entre lots et leur retouche (R976–R987), réseau entraîné sur Onyxia (R988, R989). Aucune ne remplit le critère ; la référence reste. Détail : SYNTHESE « Samedi : trois approches d'une autre structure », figure `nuit_approches.png`.
- Leçon : les épisodes gagnaient par lot (ordre 0,90) et perdaient nettement par coquillage (0,71). Lire les deux découpages.
- `reports/PIPELINE.md` : le pipeline rendu expliqué étape par étape. Décision « référence ou durci » : référence gardée (`reports/exposition_jury.csv`).
- Second deck, non noté, pour le point d'étape de 14 h : « exploration des données », 15 diapos (`scripts/diapo_explo.py`).
- En cours : témoin « tête seule » du réseau entraîné (file 16). Gel des expériences à 19 h.

## sam 14:00 – 14:30
- Témoin « tête seule » lu (R990, R991) : classe 0,81, ordre 0,85. Le réseau entraîné rejoint la référence, ne la dépasse pas.
- Images macro 204 à 209 de 20_3 réintégrées sur Onyxia (0 erreur de lecture sur 413) ; indice de 20_3 : 1,66 → 1,63 ; `identifier` relancé, cinq réponses inchangées. Images micro renvoyées : identiques aux nôtres.
- Compteurs : 991 résultats, 926 comparaisons, 52 écarts nets. Decks republiés (pitch : annexe « autres approches » ; exploration : reflets).
- Critères du jury notés dans CONTEXT : la présentation et la clarté de l'approche d'abord. Suite : clarté du pitch. Gel des expériences à 19 h.

## sam 14:40 – 15:00
- Règles changées par l'équipe : gel dimanche 10 h ; jeu du jury utilisable (CLAUDE.md, CONTEXT, DECISIONS 14h45).
- « plus20_3 » (R992–R995) : 20_3 ajouté à l'apprentissage. Aucune réponse ne change sur les 27 communs, Brier d'ordre par lot net défavorable (+0,014). Modèle livré inchangé (DECISIONS 14h58, SYNTHESE).
- À reprendre avant le gel : compteurs des diapos et de SYNTHESE (ils s'arrêtent à R991).

## sam 14:45 – 15:00
- Sortie `nouveau_taxon` ajoutée à la réponse (`nacre.taxo.pipeline predire`), mesurée par `nacre.taxo.nouveau` : ordre 0/19 à tort, 2/27 détectés. Limite dite, pas une capacité (DECISIONS).
- `identifier` relancé : cinq réponses inchangées, 20_3 signalé (micro et réflectance en désaccord).
- `reports/DECISION_REPORT.md` : toutes les règles de décision, origine des valeurs, audit de surapprentissage.
- Reste : compteurs des diapos (T51), et décider si le pitch dit la limite « taxon nouveau » sur une diapo.

## sam 15:36
- Pitch : limite « taxon jamais vu » ajoutée à la diapo « suite » et à ses notes (9 min 45 s). Deck principal republié, version 1796481367-9fbc.

## sam 15:50
- Pitch refait à la demande de l'équipe : 17 diapos au fil (plan, quatre choix, modèle exact, résultats, six réponses, découvertes, conseils), 8 min 55 s ; anciennes diapos en annexe « détail du pitch ». Deck principal : version 1796482227-0408.
- Reste : répétition à voix haute par l'équipe ; compteurs (T51) ; nom de l'équipe sur la couverture.

## sam 16:00 – 16:28
- Ancien pitch supprimé (en ligne et `reports/diapo`). Nouveau diaporama en LaTeX Beamer dans `pitch/` : thème, titre, plan, trois diapos types ; compile ici sans téléchargement (`--disable-installer`).
- En attente : validation du plan et de l'allure par l'équipe, puis les onze diapos restantes et leurs figures (`scripts/figures_pitch.py`).


## sam 16:35 – 17:15
- Diaporama Beamer complet : 15 diapos de fond, 8 graphiques vectoriels, plus mise en œuvre, impacts sociaux et environnementaux, usage de l'IA, règle de sobriété. Compile ici (sans téléchargement) et sur Overleaf (import du zip, Fira Sans).
- À décider par l'équipe (T56) : basculer ou non le modèle rendu sur la tuile réduite ; relire la diapo IA. Reste T51 (compteurs) et les répétitions.

## sam 17h46
- Organisateurs : aucun taxon nouveau dans le jeu de test. Mode `--monde-clos` ; 20_3 : « Gastéropode > Trochida » par élimination (confirmé par son étiquette) ; quatre autres réponses inchangées. Diapos jury et limites à jour. Reste T58 (démo, SYNTHESE, DECISION_REPORT).

## sam 18h08
- Diaporama remanié à la demande de l'équipe : graphiques en barres, Méthode en trois diapos (architecture, décrire, décider) avec chaque choix, sa raison et ce à quoi il a été comparé, réseaux comparés en annexe A, seuils en annexe B. Compilé en local et sur Overleaf. Reste à l'équipe : chronométrer (une diapo de plus), T56, T58, T51.

## sam 18h22
- Banc « un seul exemple » (`nacre.taxo.unique`) : un taxon réduit à un coquillage est retrouvé parmi les 3 plus proches voisins dans 0,79 des cas à l'ordre, candidats à tort 0,13. Canal retenu comme liste « à ne pas exclure ». Aucun effet sur les cinq réponses du jury. Reste T60.

## sam 18h27
- Colonne `taxon_rare` dans le pipeline, relance monde clos : cinq réponses du jury inchangées. Limite écrite sur trois diapos, Overleaf à jour. T60 fait.

## sam 18h35
- Essai classe « taxon_rare » apprise (R996 à R1001) : n'abîme pas l'ordre mais ne reconnaît qu'un rare sur trois ; perd 4_3 au genre. Non retenue, modèle inchangé.

## sam 18h43
- Balayage des garanties de 95 à 50 % : 75 % tranche 15 coquillages sur 19 à l'ordre dont 14 justes (90 % : 8 dont 7), mais 80 et 85 % font pire. Pipeline inchangé, décision à l'équipe (T62).

## sam 18h55
- Catégorie taxon_rare en place, jury inchangé. Banc lot unique : un ordre appris sur un seul lot (3 à 4 coquillages) est retrouvé 5 fois sur 7 dans un autre lot ; Veneroida reste tranché avec la mention « non vérifié hors lot ».

## sam 19h19
- Garantie par niveau (classe 90 %, ensuite 75 %, arrêt au genre) : 13 réponses justes jusqu'à l'ordre sur 19 au lieu de 7 ; jury : 16_1 passe à Pinctada, le reste inchangé. Diapos à jour.

## sam 19h26
- Seuil d'apprentissage balayé de 1 à 6 : 2, 4, 5 identiques à 3 ; 1 n'apporte rien ; 6 retire Veneroida et gagne 1 coquillage à l'ordre, 2 à la famille. Seuil 3 gardé.
