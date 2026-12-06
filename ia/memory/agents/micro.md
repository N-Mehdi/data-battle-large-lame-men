# Carnet micro

Réécrire ce fichier à chaque relais (pas d'empilement). 60 lignes max.

## État actuel (sam 5 déc. 11 h, heure de Paris)
Référence inchangée : `dinov2reg-b:tile224-r1-n16-mid-meanpatch:tous` + logreg (R54, R56). Résultats jusqu'à R991 (sam 14 h 30) ; 926 comparaisons appariées, 52 écarts nets, tous défavorables (`reports/comparaisons.csv`). Toutes les files d'Onyxia sont finies (9 à 14). Ce qu'il faut savoir avant de relancer quoi que ce soit : (1) notre critère (écart apparié, intervalle excluant zéro) ne peut pas déclarer un gain avec 27 coquillages : il faut quatre coquillages changés dans le même sens (`reports/puissance_juge.csv`) ; le second regard est le score de Brier (`python -m nacre.eval.brier`) : aucune famille d'options meilleure aux deux niveaux (une seule option sur 190 : le vote des images, R709 et R711, niveau du hasard). (2) Hypothèse « mise au point » pour 20_4 : testée, abandonnée (R936–R939) ; 20_4 est le seul *Calliostoma* du jeu. (3) Symétries D4 : classe par lot 1,00 (R941) par franchissement de seuil (10_1 0,47 → 0,51 ; 11_4 0,46 → 0,56), aucun effet général sur dix essais (R948–R963, `reports/symetries_brier.csv`) : piste arrêtée, extraction 8 fois plus longue. (4) Modèle durci : seule protection mesurée contre la surexposition (0,79 à l'ordre jusqu'à × 1,5), rien perdu sur les images d'origine ; le pipeline rendu reste la référence (décision sam 11 h : les images du jury ne sont pas surexposées, `reports/exposition_jury.csv`). (5) Variance de la description : taxonomie 9 à 10 %, intérieur du coquillage plus de 80 % ; le lot marque à ×500 et ×1500, pas à ×200 (`reports/explo/variance.csv`). Règles de lecture de chaque essai : DECISIONS, lignes « AVANT ». (6) Regard image par image (`nacre.eval.votes`, `images_necessaires`, `quelles_images`, aucun score) : erreurs de classe = pile-ou-face, erreurs d'ordre = franches et stables ; neuf images stabilisent trois coquillages sur quatre, la marge le dit d'avance ; ni netteté ni lumière ne font mieux voter une image à coquillage égal ; les cinq réponses du jury tiennent au tirage de neuf images, 20_6 reste le plus partagé (et passe sous le seuil d'ordre avec les symétries, 0,72 → 0,69). (7) Pour que le critère tranche, il faudrait trois à quatre fois plus de coquillages (`puissance agrandir`). (8) Les probabilités sont prudentes à la classe parce que les images d'un coquillage sont réunies par moyenne des probabilités ; médiane et moyenne géométrique rendent l'ordre trop sûr (`nuit_reunion.png`) : garder la moyenne. (9) Vérifier une figure avant de la citer : `python -m nacre.eval.figures_nuit` les régénère toutes (une figure périmée a été trouvée ainsi).

## Ce qu'on sait des images micro (vu le 4 déc.)
- Toutes en 1536 x 2048, RVB, 8 bits, non compressées : pas besoin de `--maxi`.
- Dossier réel : `micro/lotXX_indY/` avec toutes les zones dedans (ex. 9 zones x 3 grossissements = 27 images), nom `P2g_3-1a_<zone>_200x<G>.tif`. Le dictionnaire annonce un dossier par zone : se fier à la colonne `sous_dossier` du CSV.
- **Incrustations du microscope sur chaque image** : date en haut à gauche, « Objectif ZS200:X… » en bas à gauche, barre d'échelle en bas à droite. Exclues des tuiles par défaut (`tuiles.INCRUSTATIONS_MICRO`) : 46 tuiles de 224 px utilisables sur 54. Tout autre traitement des images micro (texture, FFT, image entière redimensionnée) doit aussi les masquer, sinon fuite par la date.
- Échelle estimée sur les barres (à ±5 %) : ~0,74 µm/px à x200, ~0,29 à x500, ~0,10 à x1500. Une tuile de 224 px couvre ~166 / 65 / 22 µm. Tablettes bien visibles à x1500 (quelques dizaines de pixels).

## Prochaines étapes
1. Gel des expériences samedi 19 h. D'ici là, rien n'est en attente côté micro ; toute nouvelle piste a d'abord sa ligne « AVANT » dans DECISIONS.
2. Après toute nouvelle ligne de RESULTS : `python -m nacre.eval.comparaisons` (3 min), `python -m nacre.eval.brier`, puis les figures `collier mur confusions brier` de `nacre.eval.figures_nuit` et `python -m nacre.eval.figures_diapo` ; compteurs de la diapo « Choix du modèle » (`reports/diapo/project/slides/choix.html`, `notes.txt`, `pitch_questions.md`, SYNTHESE question 6).
3. Pipeline durci : essayé à part (`modeles/nacre_micro_durci.joblib`), 4 réponses sur 5 identiques ; non rendu : pipeline de référence gardé (DECISIONS, sam 11 h).
4. DINOv3 : il faut un jeton Hugging Face sur Onyxia (à poser par un humain).

## Ce qui marche / ne marche pas
- Marche : sonde linéaire sur features gelées ; ×200 seul suffit pour la classe ; spectre de Fourier à ×200 (sans réseau) à égalité avec la référence.
- Attention : luminosité, couleur et netteté seules font 0,85 à l'ordre par lot (sonde de confondants).
- Ne marche pas : 5 plus proches voisins par lot (collent au lot) ; distinguer les variantes DINOv2 entre elles (bruit) ; toute variante autour du classifieur (poids, directions de lot, réunion des images, taxons fins) ou de la description (autre réseau, couches réunies, écart-type des patchs ou des tuiles) : mêmes erreurs. Recentrer chaque lot : hasard.
- Motif : les gastéropodes non-ormeaux du lot 20 (20_4, 20_3) sont lus Lepetellida par la micro seule. Le lot 20 est plus sombre et moins net, mais à netteté égalisée 20_4 reste lu ormeau (R939) : ce n'est pas la mise au point.
- Les deux erreurs de classe (10_1, 11_4) sont des pile-ou-face autour de 0,50 : toutes les tuiles (R265) ou les symétries (R941) les font basculer, sans que les probabilités s'améliorent en moyenne.
- Exposition : les images étiquetées ont presque toutes la même luminosité (98 % entre 46 % et 75 %) ; éclaircies × 1,3, sept sur dix sortent de la plage et l'ordre tombe à 0,49 (R793). Remèdes mesurés : copies à l'entraînement (`Durci`, `Augmente`), ou tuiles en gris normalisé (piste `norme`).
- Netteté : retirer de la description ce que prédit la netteté de l'image (`SansPriseDeVue`, colonne 10 des stats de texture) corrige 20_4 à l'ordre (0,90, R785) et ne bouge que le lot 20 ; écart non net, référence gardée ; cette direction porte plus que la mise au point (R939). Retirer luminosité et contraste fait tomber les scores (R775, R777) : une part du signal s'y confond.

## Pièges et détails utiles pour le prochain Claude
- Anaconda/Windows : `import torch` plante (OpenMP en double) → `KMP_DUPLICATE_LIB_OK=TRUE`.
- Lecture du tableau : utilise `nacre.data.charger_tableau(racine)` s'il existe (T01), sinon lecture minimale du xlsx dans `cache_dinov2.lister_images_micro`.
- Tuiles : résolution native, grille centrée, tuiles >50 % saturées/noires écartées, indice `tuile` = position dans la grille complète.
- Importer numpy avant torch (sinon OMP Error #15 dans cet Anaconda).
- `imagecodecs` installé dans l'Anaconda local (TIFF compressés LZW/JPEG lisibles) ; à installer aussi sur Onyxia.
- Données sous OneDrive : vérifier que les fichiers sont bien locaux (pas « à la demande ») avant un long calcul.
- Images illisibles ou sans tuile valide : listées dans le json (`erreurs`, `images_sans_tuile`) et comptées par grossissement en fin de run.
- Symétries D4 : x8 en temps (environ 3 h sur le CPU d'Onyxia pour 981 images), aucun effet mesurable.
- Tests : `PYTHONPATH=src python -m pytest tests -q` (petit modèle aléatoire, aucun téléchargement).
- Téléchargement d'un modèle figé sur Onyxia (transfert « xet ») : `HF_HUB_DISABLE_XET=1` (voir `scripts/file8.sh`). Un processus à 0 % de CPU depuis 10 min = téléchargement bloqué, pas calcul lent.
- Les pistes qui ne demandent aucune extraction (quelques secondes) passent par `scripts/file11.sh <exp>` pendant qu'une file extrait.
- Deux extractions en même temps sur Onyxia : trois à quatre fois plus lentes chacune ; en mettre une en pause (`kill -STOP <pid>`, `kill -CONT` ensuite).
- Une seule file qui consigne sur Onyxia à la fois (les R## sont attribués par max + 1). Pendant qu'une file tourne, lancer un script sans `git pull` : `git show origin/main:<chemin> > ~/work/<fichier>.py` puis `PYTHONPATH=src python ~/work/<fichier>.py`.
- Lire un journal d'Onyxia quand les captures d'écran échouent : depuis la page de l'éditeur, `fetch('/stable-<id>/vscode-remote-resource?path=' + encodeURIComponent('/home/onyxia/work/<fichier>'))` (l'identifiant est dans les requêtes de la page) ; les commandes se tapent à l'aveugle, toujours avec un journal `> ~/work/x.log` et un mot de fin.
- Une expérience qui réutilise les features de la référence doit porter un nom de features distinct (`xtous-k1-t0`), sinon elle devient la référence des comparaisons.

## Fichiers clés
- `src/nacre/micro/tuiles.py` : `lire_image`, `decouper`, `huit_symetries`.
- `src/nacre/micro/features.py` : `ExtracteurDinov2Reg`, `calculer_cache`.
- `src/nacre/micro/cache_dinov2.py` : point d'entrée T04.
- `notebooks/micro_kaggle_t04.ipynb` : T04 sur Kaggle (plan B si Onyxia sans GPU libre) ; secret `GITHUB_TOKEN`, dataset privé en Input.
- Caches prévus : `cache/micro/dinov2reg-b__tile224-r{reduction}-n{max_tuiles}-{cls,meanpatch,mid-meanpatch}[-d4].parquet` (+ `.json`) ; essais `--limite` sous `cache/essai/`.
- Couche intermédiaire = bloc 6/12, avec la layernorm finale appliquée (comme la dernière couche).
