# Historique du projet

Journal chronologique : ce qui a été fait, les problèmes rencontrés et leur solution, et ce qui a guidé chaque choix.
Tenu à jour au fil du travail (ajouts en fin de fichier). Les chiffres officiels sont dans `memory/RESULTS.md`, les décisions courtes dans `memory/DECISIONS.md` ; ici on garde le récit et le « pourquoi ».

## 0. Avant les données (jeudi 3 – vendredi 4 déc.)

### Mise en place
- Dépôt cloné sur le PC (sous OneDrive), lecture de `CLAUDE.md` et de `memory/`. Organisation prévue au départ : 3 Claude (data-juge, micro, macro) ; cette session a pris le rôle `micro`.
- **Choix de méthode posés dès le départ** (DECISIONS du jeudi) : évaluer par coquillage `(lot, individu)` et jamais par image (les images d'un même coquillage se ressemblent : un découpage par image gonfle les scores) ; features gelées + classifieurs simples avant tout fine-tuning (très peu de coquillages) ; un taxon n'est évalué que s'il a au moins 3 coquillages.

### Code micro écrit avant d'avoir les images (T04)
- `src/nacre/micro/tuiles.py` (lecture TIFF, tuiles 224 px à résolution native, tuiles saturées ou noires écartées, 8 symétries), `features.py` (DINOv2 avec registres ViT-B gelé : CLS, moyenne des patchs, couche intermédiaire), `cache_dinov2.py` (ligne de commande), tests sur images factices.
- Pourquoi DINOv2-reg en premier : témoin robuste, libre d'accès, le plus stable au grossissement dans la littérature lue (`docs/modeles.md`). Pourquoi des tuiles natives sans redimensionnement : le grossissement porte l'échelle physique, on ne veut pas la brouiller.
- **Relecture par un agent Fable** (demandée par l'utilisateur). Défauts trouvés et corrigés : un cache périmé pouvait être relu en silence (les réglages n'étaient pas dans le nom du fichier ; un essai `--limite` écrasait le vrai cache) ; un seul TIFF illisible faisait perdre tout le calcul ; la profondeur 12/16 bits était devinée image par image (couleurs non comparables) ; les axes TIFF étaient devinés d'après la forme ; la couche intermédiaire n'avait pas la layernorm finale ; le mode 8 symétries ignorait la taille de lot.

### Problèmes d'environnement
| Problème | Solution |
| --- | --- |
| `import torch` plante sous Anaconda/Windows (OpenMP en double) | `KMP_DUPLICATE_LIB_OK=TRUE`, importer numpy avant torch |
| TIFF compressés illisibles | `imagecodecs` installé |
| Claude in Chrome « non connecté » | extension connectée au même compte Claude |
| Commandes perdues dans le terminal Onyxia | cliquer dans le terminal avant de taper |
| Service GPU Onyxia bloqué en attente (« Insufficient nvidia.com/gpu » sur les 21 nœuds) | service CPU `nacre-donnees` (15 cœurs, 100 Go) pour les données et les calculs ; Kaggle (T4 x2) préparé en plan B : `notebooks/micro_kaggle_t04.ipynb` |
| Jeton GitHub d'Onyxia invalide | jeton à accès fin `nacre-kaggle-onyxia` créé par l'utilisateur, collé par lui dans le terminal, gardé 48 h par `credential.helper cache` |
| Modules absents de l'image Onyxia (`tifffile`, `transformers`…) | `pip install` |

## 1. Questions aux organisateurs (vendredi 4 déc.)
En attendant les données, questions posées pour orienter le travail. Réponses (détail dans `memory/CONTEXT.md`) et conséquences :
- **Jeu de test caché**, évalué par les organisateurs → pipeline relançable par un tiers, prédictions sur `dataset_jury`.
- **Lot = rangement dans un musée**, sans sens biologique → mais un lot peut contenir une seule espèce : contrôle par lot indispensable.
- **Zones micro choisies arbitrairement** (netteté, variété) → pas d'appariement de zones entre coquillages, on agrège par coquillage.
- **Micro et macro sur des coquillages différents**, sauf le lot 20 → pas de fusion micro+macro par individu.
- **Étiquettes jugées fiables** → la question 5 du sujet se traite par les taxons mal séparés, pas par des erreurs.
- **Barre d'échelle incrustée** dans les images micro ; macro : même Nikon D850, mêmes conditions, pas de charte couleur.

## 2. Arrivée des données (vendredi 4 déc.)
- Zip de 32 Go sur SwissTransfer. **Choix : téléchargement direct sur Onyxia** (demande de l'utilisateur) plutôt que sur le PC : pas de transit par une connexion domestique ni par OneDrive. L'API SwissTransfer donne une URL signée ; `curl` puis `unzip` dans `~/work/donnees/`. Copie de secours du zip sur le stockage S3 d'Onyxia (terminée, 34,7 Go).
- **Structure réelle différente de l'annonce** : tableau en CSV (pas xlsx), pas de dossier `Images/`, deux jeux `dataset_etudiants` (avec labels) et `dataset_jury` (sans labels). Le code a été adapté (`e5a98cd`).
- **Images micro** : toutes en 1536 × 2048, RVB 8 bits. Échelle lue sur les barres : ~0,74 / 0,29 / 0,10 µm par pixel à ×200 / ×500 / ×1500.
- **Piège trouvé en regardant les images : incrustations du microscope** (date en haut à gauche, nom de l'objectif en bas à gauche, barre d'échelle en bas à droite). Un modèle peut apprendre la date, donc la séance, donc le lot. **Solution : les tuiles qui touchent ces zones sont exclues** (46 tuiles utilisables sur 54) (`12106da`).
- **Effectifs réels** (bien plus petits que prévu) : micro 27 coquillages en entraînement (981 images), 5 en test dont 3 lots jamais vus ; macro 5 coquillages (lot 20, 5 taxons différents) + 1 en test.
- **Constat qui structure tout : taxon et lot sont presque confondus.** Seuls Haliotis (4 lots) et les Trochida de famille inconnue (3 lots) couvrent plusieurs lots. Un bon score « par coquillage » peut donc venir du lot (même séance, même rangement). Conséquences : (a) la validation **par lot** est le chiffre honnête, et elle ressemble au test du jury (lots nouveaux) ; (b) par lot, seuls la classe et l'ordre sont évaluables ; (c) en macro, un seul coquillage par taxon : pas de classification supervisée évaluable, la macro sert à l'analyse et à la démo.

## 3. Passage en session unique (vendredi 4 déc., après-midi)
- Décision de l'utilisateur : **tout se fait dans cette seule session**, plus de répartition sur plusieurs comptes. Cette session tient les trois rôles ; les préfixes de commit (`[data-juge]`, `[micro]`, `[macro]`, `[memoire]`) restent pour dire de quelle partie du code il s'agit.
- Création de ce fichier d'historique.

### Chargeur et juge commun (T01, T02)
- `src/nacre/data/tableau.py` : lecture du CSV, `id_ind`, chemins, temps de pose « x/y » en nombre, « Inconnu » normalisé, table des coquillages, contrôles de cohérence et audit (T03).
- `src/nacre/eval/juge.py` : `evaluer` puis `consigner` (ligne de RESULTS + `reports/preds/R##.csv`).
- **Choix du juge et raisons :**
  - découpage `ind` = un coquillage laissé de côté à tour de rôle (27 coquillages : c'est déterministe, sans tirage, et l'entraînement garde le plus de données possible) ;
  - découpage `lot` = un lot entier laissé de côté (ce que le jury mesurera) ; un taxon présent dans un seul lot ne peut pas y être prédit : il reste dans l'entraînement mais n'est pas compté, et c'est écrit dans la note de la ligne ;
  - probabilités moyennées par coquillage avant le score ; balanced accuracy + F1 macro ; IC95 par bootstrap sur les coquillages ; repère « hasard » = 1 / nombre de classes ;
  - coquillages « Inconnu » et taxons de moins de 3 coquillages écartés du niveau concerné ;
  - classifieur témoin sans réglage : standardisation + régression logistique (C = 1) ;
  - `split="image"` gardé seulement pour montrer la fuite (T08) ; test de permutation et comparaison appariée (T13) prévus dans le même fichier.
- Tests : 16 au vert en local (données synthétiques).

### Calculs lancés sur Onyxia (CPU, 15 cœurs)
- Cache DINOv2-reg complet (16 tuiles par image) sur `dataset_etudiants` puis `dataset_jury` : ~1 s par image.
- En file derrière : mêmes caches avec réduction 2 et 4 (champ de vue plus large, surtout utile à ×1500 où une tuile ne couvre que 22 µm) et avec les 46 tuiles.

## 4. Premiers résultats micro (vendredi 4 déc., ~16 h–17 h)
Tous les chiffres : `memory/RESULTS.md` (R01 à R163), prédictions par coquillage dans `reports/preds/`.

### Audit (T03) — `reports/audit_etudiants.txt`, `reports/audit_jury.txt`
- Aucune image manquante ni en trop ; 327 zones micro × 3 grossissements ; 15 à 108 images par coquillage.
- **Piège corrigé** : la colonne `espece` ne contient que l'épithète. « margaritifera » désigne à la fois *Pinctada margaritifera* (lot 9) et *Margaritifera margaritifera* (lot 10). Le chargeur reconstruit le binôme genre + espèce.
- L'ordre s'écrit « Veneroida » dans le tableau. Le coquillage 20_3 n'a que de la macro en entraînement (Trochida, *Monodonta*) ; ses images micro sont dans le jeu du jury.

### Baseline (T06) : 3 variantes de features × 5 choix de grossissement × 2 niveaux × 2 découpages (R01–R60)
- **Bivalve / Gastéropode : 0,93 à 1,00, y compris par lot** (hasard 0,50). Le signal est net.
- **Ordre : 0,82 à 0,92 par coquillage, 0,75 à 0,85 par lot** (3 ordres évaluables, hasard 0,33 ; Veneroida tient dans un seul lot et n'est pas compté).
- **Les intervalles sont larges** (19 à 27 coquillages : ± 0,15 à 0,20). Aucune variante (CLS, moyenne des patchs, couche intermédiaire) ni aucun grossissement ne se détache de façon significative. C'est un résultat en soi : avec ces effectifs, on ne peut pas classer finement les options, donc on choisit sur la simplicité et la robustesse, pas sur un écart de 0,05.
- ×200 seul fait aussi bien que la combinaison des trois grossissements pour la classe (question 2 du sujet, à confirmer avec le banc d'extracteurs).

### Expériences autour (R61–R163)
- **Test de permutation** (`reports/permutation.csv`) : score réel 0,80 à 0,97 contre 0,21 à 0,49 quand on mélange les étiquettes entre coquillages ; p = 0,005 (le minimum possible avec 200 permutations).
- **Classifieurs** (régression logistique C = 0,01 / 1 / 100, ACP + logistique, LDA rétrécie, SVM linéaire, 5 plus proches voisins, prototypes) : équivalents dans les intervalles. **Seule différence nette : les 5 plus proches voisins chutent à 0,66 par lot au niveau de l'ordre** (contre 0,92 par coquillage). Lecture : les voisins les plus proches d'une image sont des images du même lot ; un modèle linéaire résiste mieux. → on garde la régression logistique.
- **Agrégation** : une ligne par image ou une ligne par coquillage (moyenne), même résultat.
- **Niveaux plus fins** : famille 0,95–1,00 par coquillage, 0,79–0,86 par lot (2 familles évaluables par lot) ; genre Haliotis / Pinctada 1,00 même par lot ; espèce *P. maxima* / *P. margaritifera* 1,00 par coquillage **mais chaque espèce tient dans un seul lot** : impossible de dire si le modèle reconnaît l'espèce ou le lot. On ne revendique pas ce chiffre.
- **Démo de fuite (T08)** : découpage par image, score par image : 0,87 à 0,96. Ici la fuite ne gonfle pas le chiffre de façon spectaculaire avec une sonde linéaire ; le vrai risque de ce jeu est le lot, pas l'image. (À refaire avec les plus proches voisins, plus sensibles.)

### Modèle hiérarchique et prédictions sur le jeu du jury (T10)
- `src/nacre/taxo/hierarchie.py` : un classifieur par niveau ; on descend tant que le taxon le plus probable est cohérent avec le niveau du dessus et dépasse un seuil ; sinon on s'arrête (« au moins un Gastéropode »). Seuils fixés sur les prédictions hors-pli de l'entraînement (précision ≥ 90 % parmi les coquillages gardés), jamais sur le test. Seuls les taxons d'au moins 3 coquillages sont proposés.
- Score de nouveauté : similarité au coquillage de référence le plus proche, comparée à ce qu'on observe entre lots dans l'entraînement, et liste des 3 plus proches (utile pour la démo).
- Première sortie : `reports/predictions_jury.csv` (5 coquillages). 6_1 → Haliotis ; 14_1 et 16_1 → Pinctada ; 20_3 et 20_6 → Haliotis.
- **Contrôle gratuit et alerte** : 20_3 est étiqueté Trochida (*Monodonta*) dans le tableau macro des étudiants. Le modèle le dit Lepetellida (0,93). La validation par lot l'avait annoncé : 20_4 (*Calliostoma*, Trochida, lot 20) est lui aussi classé Lepetellida quand le lot 20 est mis de côté. Les Trochida d'entraînement viennent surtout des lots 7, 15, 19 (famille inconnue) et ne ressemblent pas à ceux du lot 20. Ses plus proches voisins, eux, désignent bien 20_4 (Trochida). → piste : combiner sonde linéaire et voisins, et annoncer cette limite. Ce label ne sert qu'à vérifier, pas à régler.

### Problèmes rencontrés
| Problème | Solution |
| --- | --- |
| `joblib` / scikit-learn absents sur Onyxia : première série de baselines en échec | `pip install`, étape `installer` ajoutée à `scripts/onyxia.sh` |
| Lecture des résultats par captures d'écran lente | `scripts/onyxia.sh` : chaque étape pousse elle-même RESULTS, prédictions et journal ; lecture en local après `git pull` |
| `git pull` refusé sur Onyxia pendant qu'un calcul écrit RESULTS | attendre la fin de l'étape (elle fait son propre pull + push) |

## 5. Trancher, regarder sans étiquettes, ouvrir la macro (vendredi 4 déc., ~17 h–18 h 30)

### Comparaisons appariées (T13) — `reports/comparaisons.csv`
- Chaque option est comparée à une référence (DINOv2-reg, couche intermédiaire, tous grossissements, régression logistique) sur les mêmes coquillages, avec un intervalle sur la différence.
- **Sur 194 comparaisons, 2 seulement sont nettes** : les 5 plus proches voisins font 0,19 de moins au niveau de l'ordre par lot (R131, R159). Tout le reste (variantes de features, grossissements, champ de vue, classifieurs) est dans le bruit.
- Ce qui a guidé la suite : on ne choisit pas une option parce qu'elle gagne 0,05. À égalité, on prend la plus simple, et on le dit.

### Champ de vue (R164–R235)
- Caches avec réduction 2 (9 tuiles par image) et réduction 4 (1 tuile par image, champ ×4). Résultat : identique à la résolution native dans les intervalles. Une seule tuile réduite par image suffit presque : le signal utile est à grande échelle, pas dans le détail fin d'une tuile.

### Sans étiquettes (T11) — `reports/nonsupervise.csv`, `reports/figures/nonsup_*.png`
- Le dendrogramme retrouve seul trois grands groupes : Haliotis ; Trochida des lots 7, 12, 15, 19 ; Pinctada mêlées aux Veneroida.
- **Veneroida et Pteriida se mélangent** (deux ordres de bivalves) : c'est la confusion principale au niveau de l'ordre.
- **Les gastéropodes du lot 20 se collent aux Haliotis**, quel que soit leur ordre : 20_4 (*Calliostoma*, Trochida) est le plus proche voisin de 20_5 (*Haliotis tuberculata*), et 20_3 (jury, *Monodonta*) tombe entre les deux groupes. Effet du lot 20 (autre séance, 5 zones seulement) ou vraie ressemblance de ces nacres ? On ne peut pas trancher avec ces données ; on l'annonce comme limite.
- Plus proche voisin hors de son lot : même classe dans 89 à 93 % des cas, même ordre dans 52 à 56 %.

### Figures de synthèse (T14) — `reports/figures/carte_options_*.png`, `confusion_*.png`
- Carte des options : une ligne par option testée, score par lot et par coquillage avec intervalles. Style commun (`src/nacre/common/style.py`) : palette vérifiée pour les daltoniens, couleur attachée à l'ordre taxonomique.

### Macro : premières constatations (T05)
- Images de 5520 × 8288 px, 8 bits, 10 angles × 5 à 13 temps de pose, ouvertures f/5,6 à f/7,1. Pièce posée sur un tissu noir ; les reflets irisés apparaissent surtout entre 30° et 70°.
- Réduction ×8 de toutes les images (`~/work/cache/macro/reduit8`), planches-contact dans `reports/figures/macro_planche_*.jpg`.
- Chaîne d'analyse écrite (`src/nacre/macro/couleur_angle.py`) : fusion des poses en radiance relative, masque de la pièce, couleur (CIELAB relatif) par angle, indice d'iridescence, bande des 10 angles et GIF par coquillage.

### Problèmes rencontrés
| Problème | Solution |
| --- | --- |
| **6 images macro de 20_3 illisibles** (`Session_studio-204` à `209` : fichiers remplis de zéros). `unzip -t` ne signale aucune erreur : elles sont déjà abîmées dans le zip des organisateurs | ignorées, listées dans `reports/figures/macro_planche_erreurs.txt` ; à signaler aux organisateurs |
| Certaines images macro enregistrées en portrait (1036 × 690 au lieu de 690 × 1036) | réalignement automatique : rotation de ±90° la mieux corrélée aux autres images du coquillage |
| Un script d'attente (`while pgrep -f …`) ne finissait jamais : il se détectait lui-même | attendre sur un fichier témoin, pas sur le nom d'un processus |
| Caches supplémentaires lents (machine partagée, charge élevée) | files d'attente en arrière-plan ; le reste du travail continue sur les caches déjà prêts |
| `git pull` refusé sur Onyxia pendant qu'une étape écrit RESULTS | chaque étape fait son propre commit + pull + push à la fin |

### Macro : premiers résultats (T05, T07, T12) — `reports/macro_couleur_angle.csv`, `reports/figures/macro_*`
- La chaîne tourne sur les 6 coquillages du lot 20 (5 étudiants + 20_6 du jury) : courbes `macro_courbes_couleur_angle.png`, bande des 10 angles `macro_angles_*.jpg`, GIF `macro_iridescence_*.gif`.
- **L'iridescence sépare nettement deux groupes** : *Haliotis tuberculata* (20_5) a un indice d'iridescence de 10,3, les quatre autres (Ostreida, *Anomia*, *Monodonta*, *Calliostoma*) entre 0,8 et 1,8. Chez l'ormeau, clarté, chroma et part de pixels colorés montent en cloche avec un maximum vers 40–50° ; chez les autres les courbes sont plates.
- **Question 3 (quels angles) :** l'information est entre 30° et 60° ; 0° et 90° ne distinguent presque rien. Un protocole réduit à 2 ou 3 angles autour de 40–50° est plausible. À dire avec prudence : 6 coquillages, un seul lot.
- **Question 1 (micro et macro) :** le coquillage inconnu 20_6 a la même signature macro que l'ormeau (indice 10,1, pic à 40°), et le modèle micro le dit aussi Haliotis (0,72) : deux modalités indépendantes concordent. Pour 20_3 (*Monodonta*), la macro le range avec les non-irisés alors que la micro le prenait pour un Haliotis : la macro corrige ici la micro. C'est un indice de complémentarité, pas une preuve (un coquillage par taxon).
- Limites : valeurs relatives (pas de charte couleur), masque par seuillage simple, 3 images de 20_3 réalignées, 6 illisibles.


## 6. Vendredi 16 h 30 – 17 h (heure d'Onyxia) : grille de l'an dernier, premier deck, explicabilité

### Ce qui a guidé
Un membre de l'équipe a fourni la grille d'évaluation de l'an dernier (Data Challenge #5). Elle n'est pas forcément celle de cette année, mais elle dit ce qu'un jury regarde. Trois blocs : présentation (coefficient 5), technique (10), environnemental et social (5). Dans le bloc technique : analyse des données (nettoyage, données aberrantes, compréhension métier), solution calibrée au problème (pas de complexité inutile), performance (F1 et autres erreurs), **explicabilité**, **UI/UX**, poursuite du projet. Dans le bloc environnemental : estimation de l'impact, code sobre, alternatives plus légères, effets rebonds.

Lecture critère par critère de ce qu'on avait :

| Critère de la grille | Ce qu'on avait | Ce qui manquait |
| --- | --- | --- |
| Analyse des données | audit, 4 pièges documentés (incrustations, lot = taxon, fichiers abîmés, étiquettes) | rien d'urgent |
| Solution calibrée | modèle gelé + régression logistique, CPU seul | le dire avec des chiffres de coût |
| Performance | balanced accuracy + F1 macro + IC + permutation | fusion micro/macro chiffrée |
| Explicabilité | plus proches voisins, dendrogramme | **cartes dans l'image** |
| UI/UX | rien | **fiche par coquillage / démo** |
| Impact | rien de chiffré | **durées mesurées, alternative légère** |
| Poursuite | rien d'écrit | une diapo |

### Ce qui a été fait
- **Premier deck** (11 diapos, artefact Claude privé, sources dans `reports/diapo/`, aperçu local par `scripts/apercu_diapo.py`) : une idée par diapo, titre = conclusion, chaque chiffre avec sa ligne de RESULTS. Trois figures refaites pour la diapo (`src/nacre/eval/figures_diapo.py` → `reports/figures/diapo_*.png`) : les figures d'analyse étaient trop denses pour être lues à l'écran.
- **Sobriété chiffrée** à partir des fiches des caches : 956 s sur 15 cœurs CPU partagés pour 981 images (15 696 tuiles) ; 266 s avec une tuile réduite par image (÷ 3,6), option que les comparaisons appariées ne distinguent pas de la référence. Énergie : ordre de grandeur seulement (0,04 kWh sous l'hypothèse de 150 W), à remplacer par une mesure.
- **Cartes d'explicabilité** (`src/nacre/micro/cartes.py`, étape `cartes` d'`onyxia.sh`) : la description d'une image est la moyenne des jetons de patchs et le classifieur est linéaire, donc le logit de l'image est exactement la moyenne des logits de ses patchs. On peut dessiner, patch par patch, ce qui pousse vers la classe retenue ou vers sa concurrente, sans méthode approchée (pas de Grad-CAM, pas d'attention). Pour un coquillage d'entraînement la carte est faite hors-lot. Contrôle intégré : la description recalculée est comparée au cache (écart 6e-05).

### Problèmes rencontrés

| Problème | Solution |
| --- | --- |
| Figures d'analyse illisibles sur une diapo (55 lignes, légende sur les courbes) | figures dédiées, à la taille exacte d'affichage, texte ≥ 24 px, étiquettes directes |
| Étiquettes directes qui se chevauchent quand la figure rétrécit | positions d'étiquettes fixées à la main, noms raccourcis |
| Texte coupé au mauvais endroit (« 15 / 696 », « p / = 0,005 ») | espaces insécables dans les sources des diapos |
| `git pull` sans effet sur Onyxia au premier essai | relancé ; toujours vérifier `git log` avant de lancer une étape |

### Cartes d'explicabilité : premiers résultats (niveau classe) — `reports/cartes_micro.csv`, `reports/figures/carte_classe_*`
- 10 coquillages (les 5 du jury, 5 d'entraînement traités hors-lot), une zone chacun, 3 grossissements, 46 tuiles par image.
- **Piège trouvé en regardant la première carte :** elle dessinait une grille régulière, bords de tuile d'une couleur et centres de l'autre. Les jetons de patchs du modèle portent une signature de position dans la tuile, la même pour toutes les images. Elle ne change rien à la description d'une image (toutes les tuiles ont la même grille), mais elle masque le contenu sur une carte. **Solution :** retirer à chaque jeton le profil moyen de sa position et rajouter la moyenne du profil ; la moyenne des patchs, donc la marge de l'image, reste identique (vérifié : `marge_image` = `marge_brute` sur les 30 images ; test unitaire).
- **Contrôle du calcul :** la description recalculée diffère du cache de moins de 3e-04.
- **Ce que disent les cartes :** la décision est répartie sur toute l'image. Hors-lot, **84 % des tuiles** de 224 px votent pour la bonne classe (15 images, de 70 % à 96 %) ; à l'échelle du patch de 14 px, 59 % seulement : un patch seul est peu informatif, c'est la texture à l'échelle de la tuile qui porte l'information. Aucune concentration sur un détail ni près des incrustations (exclues).
- **Lecture d'un cas :** chez *Pinctada maxima* (4_1), les tuiles en faveur de « bivalve » suivent les terrasses concentriques ; les zones floues ou sans relief hésitent ou votent « gastéropode ».
- **La carte explique une confiance basse :** 20_6 (jury) est dit gastéropode à 0,66 seulement ; à ×500, 30 % des tuiles votent gastéropode, contre 89 % à ×200. Les grossissements se contredisent.
- Deux diapos ajoutées au deck (13 au total) : les deux architectures de nacre au microscope, et l'explicabilité par tuile. Niveau ordre : en cours de calcul.

## 7. Vendredi, vers 17 h – 18 h (heure de Paris ; 16 h – 17 h UTC à l'horloge d'Onyxia) : tout essayer pour battre la référence, puis l'abstention, la fusion micro + macro, la démo et le pitch

### Ce qui a guidé
Demande de l'équipe : exploiter toutes les données, tester toutes les fusions raisonnables, viser le meilleur modèle possible, avec une abstention calibrée (la plus rare possible), une démo, la question 5 et un pitch de 10 minutes. Règle gardée : rien ne se règle sur le jeu du jury ni sur l'étiquette de 20_3, et un écart ne compte que si son intervalle exclut zéro.

### Ce qui a été essayé sur la micro (R236–R347) — `reports/comparaisons.csv`
- **46 tuiles par image au lieu de 16** (toute l'image hors incrustations, R236–R271) : ×200 seul donne 1,00 à la classe par lot ; tous grossissements 0,90 à 0,97 ; ordre 0,80 à 0,85. Pas d'écart net avec 16 tuiles.
- **Fusions** (R273–R325) : précoce (les trois sorties du réseau mises bout à bout) et tardive (une régression par bloc, probabilités moyennées), sur les sorties et sur les grossissements, à 16 et 46 tuiles. Classe 0,90 à 0,97, ordre 0,85, famille 0,79 à 0,86 : aucun gain.
- **Choix du grossissement par validation imbriquée** (R326–R347, `src/nacre/micro/selection.py`) : à chaque pli, le grossissement est choisi sur les seuls coquillages d'apprentissage. Classe par lot 0,93, ordre 0,70 à 0,75 : pas mieux, et moins bien à l'ordre. Mais le journal des choix répond à la question 2 : pour la classe, ×200 est choisi dans 6 plis et ×500 dans 7 (critère exactitude), ×200 dans 11 et ×500 dans 2 (critère probabilité du bon taxon) ; **×1500 seul n'est jamais choisi**. Pour l'ordre, aucun choix stable.
- **Modèle descendant** (P(classe) × P(ordre sachant la classe)) : ordre par lot 0,79 à 0,80, par coquillage 0,87. Pas mieux que le modèle direct.
- Bilan : 347 lignes dans RESULTS, 306 comparaisons appariées, toujours 2 écarts nets (les 5 plus proches voisins). **La référence reste DINOv2-B gelé, 16 tuiles, couche intermédiaire, tous grossissements, régression logistique.** On le dit tel quel au jury : on a cherché mieux, on ne l'a pas trouvé, on garde le plus simple.
- Encore en file sur Onyxia à 18 h (`scripts/file5.sh`, journal `~/work/file5.log`) : les caches texture et DINOv2-S sont prêts, BioCLIP 2 est en cours, DINOv2-L suit ; viendront ensuite leurs bancs et leur fusion avec la référence. Les lignes arriveront par `git pull`.

### Recherche hors du dépôt
- Pas de jeu public d'images de nacre étiquetées, pas de classifieur publié sur des micrographies de nacre : rien à réutiliser comme données. Ce qu'on en garde : les a priori physiques (nacre en colonnes des gastéropodes, en nappes des bivalves ; tablettes de 300 à 500 nm ; interférences de couches minces) et les méthodes (sonde linéaire sur modèle gelé, validation groupée, prédiction conforme, courbe risque–couverture).

### Abstention calibrée — `src/nacre/eval/conforme.py`, `reports/abstention*.csv`
- Prédiction conforme « split » : score = 1 − probabilité du bon taxon, quantile de rang ⌈(n+1)(1−α)⌉, calibrage sans le lot du coquillage testé (comme le juge). Le modèle rend un ensemble de taxons : un seul = il tranche, plusieurs = il hésite, aucun = « aucun taxon connu ne convient ».
- À 90 % : **classe** 26 tranchés sur 27 (24 justes), couverture 0,93 ; **ordre** 8 tranchés sur 19 (7 justes), 11 hésitations (1,7 taxon en moyenne), couverture 0,95 ; **famille** et **genre** : couverture 0,69, la garantie ne tient plus (deux lots par taxon : retirer un lot retire la moitié des exemples) ; **espèce** : non calibrable (7 coquillages, il en faut au moins 9).
- Ce qui a guidé : montrer où la garantie casse plutôt que de régler α jusqu'à obtenir un beau chiffre. Sur 5 coquillages d'un ordre absent de l'apprentissage, le modèle tranche à tort une fois : limite dite.

### Question 5 : incohérences — `src/nacre/taxo/incoherences.py`, `reports/incoherences_*.csv`
- **Référentiel WoRMS (consulté le 4 déc.)** : l'ordre « Pteriida » n'est plus accepté, c'est Ostreida, l'ordre du coquillage 20_1 : deux noms du tableau désignent le même ordre. Veneroida et Unionoida sont d'anciennes graphies. Pinctada est rangé dans Margaritidae par WoRMS (Pteriidae dans la littérature). *Trochus niloticus* est devenu *Rochia nilotica* (Tegulidae).
- **Nature du matériau** : la coquille d'Anomia est décrite comme calcite foliée (Checa 2018), et nous n'avons pas trouvé de nacre décrite chez les Veneridae (non vérifié) : question à poser aux organisateurs.
- **Ce que le modèle confond** : le lot 11 (Veneridae), retiré, est rangé avec les Pteriida 4 fois sur 5 ; 4_3 et 4_4 (*Pinctada maxima*) tirent vers Veneridae ; 20_4 (*Calliostoma*) est pris pour un Lepetellida à 0,76 ; erreurs de classe sur 10_1 et 11_4.
- On ne corrige aucune étiquette : on évalue avec le tableau fourni et on remet la liste.

### Micro + macro et réponse finale — `src/nacre/taxo/reponse.py`, `reports/reponse_jury.csv`
- Pas de fusion apprise possible : seul le lot 20 a les deux modalités, un coquillage par taxon. D'où une règle lisible : la réflectance ne fait qu'**écarter des ordres** de l'ensemble conforme. Seuil d'iridescence 4,3 = moyenne géométrique entre l'ormeau de référence (10,3) et la plus forte des nacres ternes (1,8), fixé sans 20_3 ni 20_6.
- Réponses à 90 % : 6_1 et 14_1 jusqu'au genre (Haliotis, Pinctada) ; 16_1 s'arrête à la classe (hésitation Pteriida / Veneroida) ; **20_6** : la micro hésitait entre Lepetellida et Trochida, l'iridescence forte (10,1) écarte Trochida → Haliotis ; **20_3** : la micro allait jusqu'à Haliotis, l'iridescence faible (1,7) écarte Lepetellida → on s'arrête à gastéropode. Contrôle après coup : 20_3 est un Monodonta. La macro précise dans un cas et corrige dans l'autre.

### Démo et pitch
- **Démo** (`scripts/construire_demo.py`, `scripts/demo_gabarit.html` → `reports/demo/index.html`, artefact privé) : une fiche par coquillage du jury (échelle taxonomique avec ensembles conformes, garantie 80 / 90 / 95 %), lecteur des dix angles d'éclairage à côté d'une référence, vote par tuile, chiffres du modèle, étiquettes à vérifier.
- **Deck** refait en 17 diapos pour 9 min 05 (`reports/diapo/project/`), avec trois figures nouvelles ou mises à jour (`figures_diapo.py` : comparaisons, abstention ; capture de la démo). Ordre : problème, données, pièges, juge, résultats, choix, abstention, explicabilité, réflectance, réponse micro + macro, démo, incohérences, sobriété, six réponses, suite.
- **Script minuté** : `reports/diapo/notes.txt` est la source du texte dit ; `scripts/diapo_typo.py` l'écrit dans les notes de chaque diapo et dans `reports/diapo/PITCH.md` (tableau des durées, texte, 13 questions probables avec réponse et preuve).

### Problèmes rencontrés

| Problème | Solution |
| --- | --- |
| Deux lignes de RESULTS (R332, R335) contiennent une barre verticale dans le nom du classifieur (« P(ordre \| classe) ») et cassaient la lecture du tableau | lecteur rendu tolérant (`nacre.eval.figures.lire_results`) ; les lignes ne sont pas modifiées ; le texte écrit désormais « sachant la classe » |
| Le calibrage conforme lancé avant l'arrivée des probabilités du jury | relancé par l'étape `analyses` d'`onyxia.sh` |
| Gabarit de la démo trop long pour passer par la ligne de commande sous Windows | écrit comme fichier, données injectées par le script |
| Espaces insécables posés aussi dans les balises : la classe « t28 espace » devenait un seul mot et la marge disparaissait | `diapo_typo.py` ne touche plus que le texte entre les balises |
| Une référence arrière de remplacement (barre oblique inverse + 1) transformée en caractère de contrôle par le terminal local | vérification systématique des fichiers produits ; `chr(92)` dans les scripts lancés depuis le terminal |
| Les extracteurs supplémentaires sont lents (machine partagée, sans carte graphique) | chaîne en arrière-plan ; le pitch ne dépend pas de leur résultat |

### Ce qui reste aux humains
Nom de l'équipe sur la couverture ; signaler aux organisateurs les 6 fichiers macro illisibles de 20_3 et poser la question Anomia / Veneridae ; mesure réelle de la consommation ; répétitions chronométrées ; décider du partage de la démo et du deck (ils contiennent des images du challenge : vérifier le règlement avant tout lien public).

## 8. Vendredi, vers 18 h – 18 h 30 (heure de Paris) : texture sans réseau, DINOv2-S, sonde de confondants

### Ce qui a guidé
Les caches texture et DINOv2-S étaient prêts, mais la chaîne `file5` attendait la fin de toutes les extractions (BioCLIP 2 puis DINOv2-L, lentes sur une machine partagée chargée à 30) avant de lancer le moindre banc. Remplacée par `scripts/file6.sh` : les bancs des caches prêts partent tout de suite, les autres attendent `FILE3_FINIE`.

### Résultats (R348–R442) — `reports/comparaisons.csv` : 390 comparaisons, 15 écarts nets, tous défavorables aux options
- **Sonde de confondants** (luminosité, contraste, couleur moyenne, netteté, sans texture ni réseau ; R348–R355) : classe par lot 0,79 [0,64–0,93], **nettement** sous la référence (0,93) ; mais **ordre par lot 0,85 [0,69–1,00], comme la référence**. À l'ordre, on ne peut donc pas exclure que le score vienne en partie de la couleur ou de la prise de vue. Limite ajoutée au deck.
- **Spectre de Fourier** (profil radial du spectre en niveaux de gris, 22 nombres par tuile, sans réseau ; R359–R370) : à ×200, classe par lot 0,93 et **ordre par lot 0,90 [0,78–1,00]** : jeu égal avec la référence (écart non net). Tous grossissements mélangés : 0,70 à la classe, nettement moins bien (les spectres d'échelles différentes se brouillent). Les trois grossissements mis bout à bout par zone : 0,97 à la classe. Le signal de la classe et de l'ordre est donc une affaire de fréquences spatiales à ×200, et il ne dépend pas de la couleur.
- **LBP, GLCM** (R371–R394) : 0,78 à 0,89 à la classe par lot, 0,70 à 0,85 à l'ordre : en dessous ou dans le bruit.
- **DINOv2-S** (quatre fois moins de paramètres que B ; R407–R442) : classe par lot 0,89 à 1,00, ordre par lot 0,71 à 0,80 : aucun écart net avec B.
- **Les features reconnaissent le lot** (R356–R358) : 0,89 pour la référence, 0,76 pour les statistiques techniques (lots de 3 coquillages ou plus). Attendu, puisque trois de ces lots n'ont qu'un taxon ; c'est le piège « lot = taxon », mesuré.

### Ce qu'on en fait
- **On ne change pas de modèle.** La référence a été fixée avant de voir ces lignes ; prendre maintenant la meilleure de 390 options reviendrait à choisir sur les plis de test. Mais on le dit : un réseau quatre fois plus petit ou un spectre de Fourier à ×200 font jeu égal, ce qui ouvre un protocole d'atelier encore plus léger.
- **Second avis sans réseau sur le jeu du jury** (`reports/predictions_jury_fft200.csv`, même classifieur, descripteur de Fourier à ×200) : même classe et même ordre en tête que le réseau pour les cinq coquillages, y compris 20_3 dit Lepetellida. L'erreur sur 20_3 n'est donc pas un artefact du réseau : elle est dans l'image micro (ou dans le lot 20), et c'est bien la réflectance qui la rattrape. Affiché dans la démo (ligne « Second avis ») et sur la diapo du jury.
- Deck, démo, script et questions mis à jour (442 essais, 390 comparaisons ; nouvelle question probable : « le modèle ne lit-il pas seulement la couleur ? »).
- En attente : BioCLIP 2 et DINOv2-L (extraction en cours), puis la fusion de la référence avec chaque autre description (`file6`, journal `~/work/file6.log`).

### Problèmes rencontrés

| Problème | Solution |
| --- | --- |
| Une chaîne qui attend la fin de toutes les extractions retarde les résultats déjà calculables | chaîne découpée : ce qui est prêt part tout de suite (`file6.sh`) ; arrêter l'ancienne chaîne avant, pour qu'un seul processus écrive dans RESULTS |
| Étiquette de la figure des comparaisons posée sur les traits bleus, maintenant plus nombreux | position calculée d'après le nombre de comparaisons ; texte générique (« tous sous zéro ») |
| Les espaces insécables déjà posés font échouer les remplacements de texte dans les diapos | chercher des fragments courts, ou remplacer avant de repasser `diapo_typo.py` |

## 9. Nuit du vendredi 4 au samedi 5 déc. : mission de nuit (pipeline final, trois analyses manquantes, synthèse)

Le chemin détaillé, entrée par entrée, est dans `memory/JOURNAL-NUIT.md`. La matière pour le pitch est dans `reports/SYNTHESE.md` (une réponse par question du sujet, avec ses lignes R##).

### Ce qui a guidé
La mission (`memory/MISSION-NUIT.md`) demandait : une réponse chiffrée à chacune des six questions, une ligne RESULTS par option testée, une ligne DECISIONS par choix, et un pipeline qu'un tiers relance sans réentraîner. La plupart des étapes étaient faites depuis l'après-midi. Il manquait le pipeline, trois analyses (quels angles et quelles poses en réflectance, combien de zones en micro, les étiquettes douteuses), la fin du banc d'extracteurs et la synthèse. Règle gardée : écrire le critère dans DECISIONS avant de lancer chaque série.

### Ce qui a été fait
- **Pipeline final** (`src/nacre/taxo/pipeline.py`) : `entrainer` ajuste la référence sur les 27 coquillages et sauve tout ce qu'il faut pour répondre (classifieurs, seuils conformes, parents, règle de réflectance, centres de référence) dans `modeles/nacre_micro.joblib` (200 ko) ; `predire` identifie un jeu avec tableau ou un simple dossier d'images, sans réentraîner. Contrôle : sur le jeu du jury, mêmes sorties que l'ancien chemin. `reports/predictions_jury.csv` porte maintenant la réponse finale en tête (`reponse_finale`), l'ancienne lecture par seuils est renommée `reponse_seuils`.
- **Question 3, protocoles de réflectance réduits** (`src/nacre/macro/protocole.py`, `reports/macro_protocoles.csv`, `reports/figures/macro_protocoles.png`) : 76 protocoles (jeux d'angles × traitement des poses). L'information est entre 30 et 60° ; 40° et 50° seuls séparent l'ormeau des nacres ternes aussi bien que les dix angles (rapport 5,6 contre 5,7, avec 18 images au lieu de 83) ; une seule pose courte garde l'essentiel (5,0), une pose longue seule divise la séparation par deux (2,5) ; 0° et 90° seuls ne séparent presque plus (1,6). Analyse sur six coquillages : on le dit comme piste d'allègement, pas comme résultat.
- **T07, la réflectance passée par le juge** (R467–R479) : 5 coquillages, classe, un coquillage retiré. Intervalles qui couvrent le hasard, scores sans ordre d'un angle à l'autre. C'est la preuve chiffrée qu'un classifieur n'a rien à apprendre ici, et la raison du choix des descripteurs physiques.
- **Question 6, nombre de zones par coquillage** (R443–R466, `reports/figures/robustesse_zones.png`) : avec une seule zone, l'ordre par lot tombe à 0,50–0,64 et l'écart à la référence est net dans les trois tirages ; avec deux zones, un tirage sur trois reste nettement moins bon ; à partir de trois, plus d'écart net ; à cinq, les scores rejoignent la référence. Consigne d'atelier : au moins trois zones, cinq de préférence. Point de départ de cette analyse : en testant le pipeline sur deux zones de 20_6, sa classe basculait.
- **Étiquettes douteuses** (`src/nacre/eval/douteux.py`, `reports/etiquettes_douteuses.csv`) : le principe de cleanlab recodé sur les probabilités hors-pli du juge. Aucune étiquette douteuse : les erreurs du modèle restent sous le seuil de confiance du taxon préféré. Cela rejoint l'avis des organisateurs.
- **BioCLIP 2** (R480–R503) : jeu égal avec la référence, aucun écart net.
- **Question 6, courbe d'apprentissage** (R504–R521, `reports/figures/courbe_apprentissage.png`) : la référence apprend sur 25, 50 ou 75 % des lots de chaque pli, le test ne change pas (`evaluer(part_train=…)`). Le score monte jusqu'au bout, sans plateau : avec un quart des lots, la classe est nettement moins bonne dans les trois tirages. Ce qui limite, c'est le nombre de lots, pas le modèle ni le nombre de zones. Idée venue en attendant DINOv2-L : la question 6 demandait « peu de données », et nous n'avions mesuré que les zones.
- **DINOv2-L** (R522–R557) et **fusions avec la référence** (R558–R683) : jeu égal. Un réseau trois fois plus gros ne fait pas mieux, et ajouter une seconde description à la référence (texture, DINOv2-S, BioCLIP 2, DINOv2-L) ne déplace rien de façon nette. Avec la courbe d'apprentissage, cela donne une lecture simple : ce n'est pas la description qui limite, c'est le nombre de lots.
- **Bilan des comparaisons** : 618 comparaisons appariées, 30 écarts nets, tous défavorables aux options (15 pour les 5 plus proches voisins et la texture, 6 pour « une ou deux zones », 9 pour « moins de lots »).
- **Synthèse** (`reports/SYNTHESE.md`), carte des options régénérée avec les 683 lignes, démo locale reconstruite.

### Problèmes rencontrés

| Problème | Solution |
| --- | --- |
| `file6` attendait la fin de l'extraction DINOv2-L pour lancer le banc BioCLIP 2, déjà prêt | `scripts/file7.sh` : ce qui est prêt part tout de suite ; l'ancienne file est arrêtée avant, pour qu'un seul processus écrive dans RESULTS |
| Deux processus qui consignent en même temps donneraient le même numéro R## | une seule file sur Onyxia à la fois ; les calculs de la nuit sont enchaînés derrière un fichier témoin (`NUIT1_FINIE`) |
| « Confident learning » par lot : un taxon tenu dans un seul lot a un seuil nul quand son lot est retiré, et tout devenait douteux | seuls les coquillages évalués par le juge sont examinés |
| Les notes « k zone(s) par coquillage » étaient prises pour l'agrégation par coquillage (R84–R107) par deux filtres, et sortaient des comparaisons | filtres resserrés sur « une ligne par coquillage » |
| La référence des comparaisons est la dernière ligne portant son nom de features : une ligne « zones » avec le même nom l'aurait remplacée | nom de features distinct pour ces lignes (`xtous-k1-t0`) |
| Les lignes macro (5 coquillages) n'ont pas les mêmes coquillages que la référence | comparaisons limitées à la micro |
| Figures : noms d'options coupés dans la carte, légende sur les points, axe en notation scientifique | marges calculées à l'enregistrement, légendes sorties du tracé, axe linéaire ; figure des protocoles refaisable en local (`--figure-seule`) |
| `reports/predictions_jury.csv` portait une colonne `reponse` (anciens seuils) différente de la réponse rendue | réponse finale en tête du fichier, ancienne colonne renommée |
| `git pull` local refusé quand la tâche d'attente fait un `git fetch` au même moment | relancer ; toujours `git pull --rebase origin main` |
| DINOv2-L : le processus d'extraction tournait depuis 24 min sans calculer ; le téléchargement du modèle (1,2 Go) était figé à 64 Mo (transfert « xet » de Hugging Face) | diagnostic par le temps de calcul consommé (34 s en 24 min) et le fichier `.incomplete` ; `scripts/file8.sh` retélécharge en HTTP simple (`HF_HUB_DISABLE_XET=1`), avec délai et trois essais, et prévoit la suite sans le modèle s'il ne vient pas |

### Changement de plan
- Le deck et la démo publiés (artefacts privés) ne sont pas mis à jour cette nuit : la mission interdit de toucher au deck et de publier hors du dépôt. Les chiffres de la diapo « Choix » (442 essais, 390 comparaisons) sont donc en retard sur le dépôt (683 lignes, 618 comparaisons) : à reprendre samedi par l'équipe, ou par Claude sur demande.
- cleanlab et UMAP ne sont pas installés : remplacés par le principe recodé (27 lignes) et par l'ACP et le dendrogramme déjà faits.

### Bilan de la nuit (ven 4 déc., 20 h 35)
La mission est finie avant l'heure limite : toutes les tâches de `memory/MISSION-NUIT.md` sont cochées dans TASKS, sauf celles des humains (T15, T16, T17). Le détail, entrée par entrée, et la liste « fait / pas fait / bloqué / à décider » sont dans la dernière entrée de `memory/JOURNAL-NUIT.md`.

- **Ce que la nuit a changé dans le discours.** Le modèle rendu n'a pas bougé, et c'est le résultat : 618 comparaisons appariées, aucune option meilleure que la référence (réseau plus petit, plus gros, spécialisé dans le vivant, texture, fusions). En face, la courbe d'apprentissage monte jusqu'au dernier lot ajouté (R504–R521). La limite est dans les données, pas dans le modèle : c'est un message pour l'atelier (acquérir des lots nouveaux, trois à cinq zones par pièce, deux angles de réflectance bien choisis) autant que pour le jury.
- **Ce qui a guidé.** Écrire le critère avant chaque série (DECISIONS, lignes « AVANT de lancer ») ; ne jamais retenir une option sur quelques points ; quand un calcul n'avance pas, regarder ce que fait le processus avant d'attendre (le téléchargement figé de DINOv2-L aurait coûté la nuit).
- **Ce qui reste aux humains.** Reprendre les chiffres de la diapo « Choix du modèle » (le deck publié date de 18 h), décider si les consignes d'acquisition entrent dans le pitch, DINOv3 si un jeton est posé avant le gel de samedi 19 h, répétitions, vidéo de secours.

**Ajout, ven 4 déc. 20 h 35.** À la demande de l'équipe, la diapo « Choix du modèle » a été reprise avec les comptes à jour (683 résultats, 618 comparaisons, 30 écarts nets) et les options testées dans la nuit (DINOv2-L, BioCLIP 2) ; la note de l'orateur finit sur « ce qui limite, ce sont les données, pas le modèle ». Deck et démo republiés (toujours privés). Les questions probables gagnent une ligne sur la courbe d'apprentissage (`reports/diapo/pitch_questions.md`). Le reste du deck n'a pas bougé : faire entrer ou non les consignes d'acquisition dans le pitch reste une décision de l'équipe.

## 10. Nuit du vendredi 4 au samedi 5 déc., seconde partie (à partir de 21 h, heure de Paris) : regarder les données, chercher encore, comprendre une erreur

Demande de l'équipe, vendredi soir : continuer toute la nuit, essayer d'améliorer le modèle, ouvrir des pistes, et ajouter au deck des graphiques d'exploration des données avec une direction artistique nacrée. L'interdit de la mission de nuit sur le deck est donc levé pour ces ajouts ; les deux artefacts restent privés. Le détail est dans `memory/JOURNAL-NUIT.md`, les chiffres dans `reports/SYNTHESE.md` (« Seconde partie de la nuit »).

### Ce qui a guidé
- Après 618 comparaisons sans gagnant, changer encore d'extracteur avait peu de chances de payer. Deux autres angles restaient : regarder les données elles-mêmes, sans modèle, et partir des erreurs de la référence (cinq coquillages) plutôt que du score.
- Garder la discipline quand on cherche beaucoup : intention écrite dans DECISIONS avant chaque série, une ligne RESULTS par option, la référence ne change que sur un écart apparié net. Avec 19 coquillages évaluables à l'ordre, essayer vingt variantes et garder la meilleure serait du réglage sur le test.
- Le jeu du jury ne sert qu'à des analyses de sensibilité (que deviennent les réponses si… ?), jamais à choisir ; 20_3, dont on connaît l'ordre par le tableau de réflectance, sert de témoin, avec une prédiction écrite avant de regarder.

### Ce qui a été fait
- **Exploration des données, neuf diapos d'annexe** (`src/nacre/eval/exploration.py`, `figures_explo.py`, `reports/explo/`, `reports/figures/explo_*.png`) : composition du jeu, lots et ordres, galerie, nuancier des couleurs moyennes, carte sans étiquettes, ressemblance entre coquillages, prise de vue par lot, place du jury, spectres. Direction artistique commune : fond perle, filet irisé, une couleur par ordre. Constats : douze lots sur treize ne contiennent qu'un ordre ; le lot 20 est plus sombre et moins net que les autres ; le lot rapproche deux coquillages presque autant que l'ordre.
- **Anatomie des erreurs** (`figures_nuit.py`, `nuit_erreurs.png`) : les cinq erreurs de la référence suivent le nombre d'autres lots qui contiennent le même ordre (classe : 2 sur 8 sans autre lot, 0 sur 19 sinon).
- **Pistes autour du classifieur** (`src/nacre/micro/pistes.py`, R684–R725) : poids égaux par coquillage ou par lot, retrait de directions de lot, réunion des images par médiane, vote ou moyenne géométrique, une ligne par tuile, taxon déduit du chemin complet, extracteur choisi dans chaque pli. Même score, presque toujours les mêmes coquillages faux.
- **Sonde des couches du réseau** (R726–R753) : couches 2 à 12, écart-type des patchs. La couche 6 de la référence est sur le plateau ; rien au-dessus.
- **Stabilité des réponses rendues** (`src/nacre/taxo/stabilite.py`) : modèle réappris treize fois sans un lot ; 259 réponses sur 260 identiques.
- **La prise de vue dans la description** (R754–R785) : on retire de la description du réseau ce que prédisent des statistiques simples de l'image. Sans la luminosité et le contraste, les scores tombent (classe 0,73, ordre 0,70) : une part du signal passe par là, et treize lots ne permettent pas de dire si c'est la nacre ou l'éclairage. Sans la netteté, 20_4 est corrigé à l'ordre (0,90 contre 0,85) et seuls les coquillages du lot 20 bougent : la netteté rapproche ce lot des ormeaux. Contrôle sur le jury, prédiction écrite avant : 20_3 perd un quart de sa probabilité « ormeau » mais reste lu ormeau. L'explication tient à moitié ; la référence et les réponses ne changent pas.
- **Robustesse aux réglages du microscope** (R786–R801) : le modèle appris sur les images d'origine, testé sur les mêmes images assombries, éclaircies, teintées, floutées. La classe tient partout ; l'ordre tient à l'assombrissement, perd un coquillage au flou et à la teinte, et tombe à 0,49 quand les images sont surexposées. Floutées, les images font monter la probabilité « ormeau » des treize non-ormeaux : second test, au niveau de l'image, de l'explication de 20_4.
- **Modèle durci** (R802–R841) : le même classifieur appris aussi sur des copies modifiées des images des autres lots. Rien ne change sur les images d'origine (classe 0,96, ordre 0,85) ; sur images surexposées l'ordre remonte de 0,49 à 0,79, et à 0,75 sans avoir jamais vu ce réglage. C'est le seul écart apparié net en faveur d'une variante de tout le projet (+0,30 [+0,11 ; +0,50]). Sur le jury, mêmes vingt réponses que la référence. Décision : recommandé pour l'atelier ; la référence des comparaisons et le pipeline rendu restent en l'état cette nuit.
- **Files 9 et 10 sur Onyxia** (`scripts/file9.sh`, `file10.sh`), suite : tuiles en gris, ConvNeXt V2, symétries D4, recentrage par lot, netteté égalisée, couches réunies. Résultats ajoutés plus bas quand ils sont rendus.

### Problèmes rencontrés

| Problème | Solution |
| --- | --- |
| Une file tourne déjà sur Onyxia et consigne ; un `git pull` au milieu changerait son code | les scripts nouveaux sont lus dans `origin/main` sans toucher au dépôt de travail (`git show origin/main:<fichier> > ~/work/...`), modules en imports absolus |
| Les pistes rapides (quelques secondes) attendaient derrière deux heures d'extraction | `scripts/file11.sh` : elles passent pendant que la file 9 extrait (elle ne consigne pas à ce moment-là), avec une garde si elle a recommencé à consigner |
| Forêt des pistes : la référence de l'ordre affichait 0,80 (dernière ligne portant le même nom de features) | identifiants de la référence épinglés (R54, R56) dans `figures_nuit.py` |
| La tâche d'attente rendait la main tout de suite : le mot guetté existait déjà dans d'anciennes lignes | marqueur propre à la série attendue |
| Note d'une diapo plus affirmative que les chiffres (« choisie avant de regarder », « la couleur seule atteint 0,85 ») | notes relues contre RESULTS et corrigées avant publication |
| Hypothèse séduisante (« le flou est lu comme un ormeau ») appuyée sur une corrélation portée par un seul coquillage | trois tests écrits d'avance : tuiles les plus nettes (non), retrait de la netteté dans la description (oui pour 20_4), témoin 20_3 (à moitié) ; on dit les trois |

### Ce que cette partie de la nuit change dans le discours
- Le modèle rendu ne bouge toujours pas, mais on sait mieux pourquoi il se trompe : là où il ne reste qu'un lot du même ordre, et dans le lot 20 parce que sa mise au point le rapproche des ormeaux.
- Une amélioration, enfin, et elle ne porte pas sur le score : un modèle qui résiste à une surexposition, obtenu en partant d'une fragilité mesurée et non d'un essai de plus. Le critère était écrit avant.
- Une limite à dire nous-mêmes : une part du signal se confond avec la luminosité et le contraste des images. La réponse honnête est « avec treize lots on ne peut pas trancher », et la consigne d'acquisition qui en découle (mêmes réglages d'un lot à l'autre, plusieurs lots par taxon).


### Suite, de 23 h à minuit : trois fragilités mesurées, et d'où elles viennent
- **Le pipeline durci, essayé à part.** Le modèle durci a été passé dans le pipeline complet (seuils recalculés, règle de réflectance), dans des fichiers séparés. Règle écrite avant : si une réponse finale diffère, on garde le pipeline rendu. Quatre réponses sur cinq sont identiques ; 16_1 descend de « Bivalve » à Pinctada. On garde donc le rendu. Le plus utile est la raison : les probabilités de 16_1 n'ont presque pas bougé, c'est le seuil conforme de l'ordre qui a sauté de 0,14 à 0,26, parce qu'il se lit sur le deuxième coquillage le plus mal lu parmi dix-neuf.
- **Ce constat est devenu une mesure.** `nacre.taxo.seuils` rejoue la règle d'arrêt 2 000 fois en tirant au sort les coquillages de calibrage, sans image et sans étiquette du jury. Quatre réponses rendues tiennent dans 98,9 % des tirages ou plus ; 16_1 s'arrête à « Bivalve » six fois sur dix et descend plus bas quatre fois sur dix, jamais vers une autre branche. Ce qui guide : dire au jury quelle part de la réponse est solide (le taxon) et laquelle est fragile (la profondeur), au lieu de présenter le seuil comme une vérité.
- **Pourquoi la surexposition casse le modèle.** La réponse était dans les tables d'exploration : les images ont presque toutes la même exposition (98 % entre 46 % et 75 % de luminosité). Assombries, elles restent dans ce que le jeu contient ; éclaircies, sept sur dix en sortent. Figure `nuit_exposition.png`. Deux suites lancées, intentions écrites avant : la courbe complète (`dose`, file 12) et un remède sans copies (`norme`, file 13).
- **Le gris.** La file 9 a rendu les bancs « tuiles en gris » et « gris, lumière et contraste fixés par tuile » : scores de la référence aux deux niveaux, mêmes coquillages faux à l'ordre (R842–R857). C'est la réponse la plus directe à « le modèle lit-il la couleur ? » : non, il lit la texture. Elle corrige aussi notre lecture d'hier soir : la chute observée en retirant luminosité et contraste de la description venait de la confusion entre lots, pas d'une lecture de l'exposition.
- **Une planche de plus pour montrer les données.** `explo_empreintes.png` : le spectre de texture de chaque coquillage dessiné en éventail, rangé par ordre. On y voit, avant tout modèle, que 20_4 (Trochida) porte l'empreinte des ormeaux, comme 20_3 et 20_6 du jury.

| Problème (suite) | Solution |
| --- | --- |
| Le fichier d'ordre du deck réécrit avec une autre mise en forme (92 lignes de différence pour deux diapos ajoutées) | format d'origine retrouvé par comparaison avec la version du dépôt, puis réécrit à l'identique |
| Étiquettes qui se chevauchent sur les deux nouvelles figures (traits du jury sur les graduations, noms sur le trait du seuil) | couloir réservé au jury au-dessus de l'axe ; étiquettes posées du côté opposé au seuil |
| Le « leave-one-out » ne montrait pas la fragilité du seuil (retirer un coquillage ne fait que l'abaisser) | bootstrap des scores de calibrage, vérifié par le calcul direct (39 % attendu, 40 % obtenu) |


### Après minuit : relire les essais plutôt qu'en ajouter
- **Ce qui a guidé.** À minuit le dépôt contenait 863 lignes de résultats et autant de fichiers de prédictions par coquillage. Avant d'ajouter un essai de plus, nous les avons relus dans l'autre sens : non plus « quel score pour quel modèle », mais « quel coquillage est faux, et pour combien de modèles ».
- **Le mur des essais** (`nuit_mur.png`). Une ligne par coquillage, une colonne par essai. À l'ordre, trois coquillages (4_4, 20_4, 4_3) sont faux dans neuf essais sur dix ou plus, quel que soit le réseau, la couche, le classifieur ou le prétraitement ; les autres presque jamais. La file 9 l'a confirmé dans la foulée : ConvNeXt V2, un réseau convolutif sans rapport avec DINOv2, fait exactement ces trois erreurs (R864–R887). Le plafond est dans les données.
- **Lot ou taxon ?** (`nuit_lot_taxon.png`). Le recentrage de chaque lot sur sa moyenne (file 10) fait tomber le modèle au hasard (R889, R891). Ce n'est pas une surprise, douze lots sur treize ne contenant qu'un ordre, mais c'est maintenant une mesure : le signal est entre les lots. Le contrôle inverse était déjà dans nos prédictions : le lot 20, seul lot mêlant bivalves et gastéropodes, est lu sans erreur à la classe quand il est tenu à l'écart. À l'ordre, ce contrôle ne passe pas, et nous le disons.
- **Une hypothèse rétrogradée.** La netteté égalisée (toutes les tuiles floutées de la même façon) ne corrige pas 20_4. L'explication « le flou est lu comme un ormeau » garde un test pour, une réplique partielle et un test nul : elle reste en annexe, présentée comme hypothèse.

| Problème (après minuit) | Solution |
| --- | --- |
| Le script des annexes réécrit les notes des diapos à partir de `notes.txt` : une correction faite dans le html seul a été annulée | corriger à la source (`notes.txt`), puis relancer `scripts/diapo_typo.py` |
| Une phrase de la figure « lot ou taxon » disait qu'aucun lot ne mêle deux ordres présents ailleurs ; le lot 20 en mêle deux (Trochida, Lepetellida) | phrase et SYNTHESE corrigées avant publication : le contrôle existe à l'ordre et il ne passe pas |
| Deux extractions en même temps sur Onyxia (symétries D4 et gains d'exposition) : chacune trois à quatre fois plus lente | laissé tel quel (le total ne change pas), fin attendue vers 4 h au lieu de 2 h 30 |


### 0 h 30 – 1 h : montrer le plafond, et une dernière idée sur la description
- **Ce qui a guidé.** Les deux extractions simultanées se gênaient ; nous avons mis les symétries D4 en pause pour finir d'abord les trois essais qui ont une règle de lecture écrite (courbe d'exposition, gris normalisé, netteté égalisée). Pendant ce temps, pas de calcul nouveau : des figures tirées de ce qui est déjà enregistré.
- **Le collier** (`nuit_collier.png`). Une perle par essai, rangée par score. À l'ordre, 94 % des essais par lot tombent dans l'intervalle de la référence et six seulement dépassent son score, sans écart apparié net ; la traîne basse est faite des essais où nous avions retiré des zones ou des lots exprès. C'est la réponse en image à « pourquoi ne pas avoir pris le meilleur de vos essais ? ».
- **Les voisins** (`nuit_voisins.png`). Les trois coquillages lus faux à l'ordre, à côté de leur plus proche voisin du bon ordre et de leur plus proche voisin de l'ordre lu, hors de leur lot. Dans les trois cas le voisin de l'ordre lu est nettement plus proche (0,63 contre 0,26 ; 0,55 contre 0,39 ; 0,61 contre 0,08), et cela se voit sur les tuiles. Le classifieur suit la description ; c'est le jeu qui ne contient pas de quoi rapprocher ces coquillages de leur ordre.
- **Une idée née de cette figure, essayée tout de suite.** Les tuiles des coquillages faux semblaient plus hétérogènes. Intention écrite, puis essai : décrire chaque image par la moyenne et l'écart-type de ses tuiles (R912–R919). Mêmes scores, mêmes erreurs ; l'impression ne se confirme pas. Piste abandonnée en vingt minutes, ligne dans DECISIONS.
- **Les consignes** (`nuit_consignes.png`). Six consignes d'acquisition pour l'atelier, chacune avec les lignes de RESULTS qui la fondent : c'est ce que nos mesures permettent de demander, pas davantage.

| Problème (0 h 30 – 1 h) | Solution |
| --- | --- |
| Deux extractions en même temps : trois à quatre fois plus lentes chacune | D4 mise en pause (reprise automatique après la file 14) ; les essais à règle écrite passent d'abord |
| Palette de cinq familles pour le collier : deux couleurs trop proches pour un daltonien | palette réduite à trois couleurs validées deux à deux, plus un gris neutre |


### 1 h – 2 h : la courbe d'exposition entière
- **Ce qui a guidé.** Nous savions que le modèle d'origine perd l'ordre sur des images éclaircies de 30 %, et que le modèle durci le garde. Restait à savoir jusqu'où, et si un remède plus simple (des tuiles en gris à lumière et contraste refixés) suffisait. Les règles de lecture étaient écrites avant.
- **Résultat** (`nuit_dose.png`, R920–R935). Le modèle durci tient jusqu'à des images éclaircies de moitié (0,79 à l'ordre, contre 0,33 pour le modèle d'origine, écart apparié net). Le gris normalisé ne protège pas (0,59 puis 0,33) : ce que le modèle lit sur une image surexposée, c'est la texture perdue dans les zones saturées, pas la clarté. Seules les copies à l'entraînement protègent.

### 2 h 40 – 3 h 30 : une hypothèse abandonnée, et un critère mis à l'épreuve
- **Le test décisif de la mise au point** (`nuit_netegale.png`, R936–R939). Toutes les tuiles ramenées à la netteté du lot le plus flou, à l'apprentissage comme au test. La règle écrite à 0 h 29 disait : sous 0,5 pour 20_4, hypothèse soutenue ; à 0,7 ou plus, abandonnée. Résultat : 0,85. L'explication « 20_4 est lu ormeau parce qu'il est flou », que nous portions depuis la veille, est abandonnée, et le deck le dit (diapo retitrée, diapo « test décisif » ajoutée, consigne « même mise au point » ramenée à une précaution). En relisant la taxonomie pour corriger le texte, nous avons vu que 20_4 est le seul coquillage de sa famille dans tout le jeu : c'est le même motif que les autres erreurs.
- **Trois grossissements, trois avis** (`nuit_avis.png`). Relecture de prédictions vieilles de deux jours : à la classe, la référence est juste sur les 24 coquillages où les trois grossissements, pris séparément, sont d'accord ; ses deux erreurs sont dans les trois désaccords. Constat fait après coup, donc répliqué sur deux autres descriptions avec une règle écrite avant (même sens), puis appliqué au jeu du jury sans rien changer aux réponses (cinq coquillages unanimes). À l'ordre le signal est faible : 20_4 est lu ormeau à tous les grossissements.
- **Deux arbres** (`nuit_arbres.png`). La taxonomie en face du regroupement des images sans étiquette. Les ordres s'y retrouvent en grande partie, les classes non, et les trois erreurs d'ordre y sont déjà rangées avec l'ordre que le modèle leur donne. Entre lots différents, le même ordre rapproche autant (0,35) que le même lot (0,36).
- **Ce que le juge peut voir** (`nuit_puissance.png`). En cherchant combien d'erreurs il faudrait corriger pour qu'un gain soit « net », nous avons trouvé que notre critère ne pouvait pas en déclarer un : il faut quatre coquillages d'écart, et la référence n'a que deux et trois erreurs. Même un modèle parfait n'aurait pas été déclaré nettement meilleur. La phrase « aucun écart net en faveur d'une option » ne prouvait donc pas ce qu'elle semblait dire, et nous l'avons corrigée partout.
- **Le second regard** (`nuit_brier.png`). Pour ne pas en rester là : le score de Brier, qui lit les probabilités et peut voir un gain. Règle écrite avant (5 % d'écarts nets attendus par hasard ; une même famille aux deux niveaux pour parler de signal). À la classe, 12 % d'écarts favorables, presque tous à ×200 seul ; à l'ordre, 4 %. Aucune option meilleure aux deux niveaux : la référence reste, et cette fois le regard pouvait voir.

| Problème (1 h – 3 h 30) | Solution |
| --- | --- |
| Les captures d'écran de l'onglet Onyxia échouent (délai dépassé) : plus moyen de lire le terminal | lecture des journaux par une requête de la page elle-même vers le serveur de fichiers de l'éditeur ; les commandes se tapent toujours à l'aveugle |
| Limite d'usage atteinte vers 2 h, en plein suivi des files | arrêt propre (tout poussé, guetteur arrêté), reprise à 2 h 40 sur l'état du dépôt ; les files d'Onyxia avaient continué seules |
| La formulation du « remède » pour 20_4 (« un second lot de gastéropodes non-ormeaux ») était fausse : il y en a déjà quatre | corrigée partout : c'est sa famille qui manque |
| Premier titre de la planche des deux arbres (« là où les arbres divergent, le modèle se trompe ») : deux contre-exemples dans la figure même | titre et texte ramenés à ce qui est vrai : les erreurs sont dans l'arbre des images, l'inverse ne tient pas |
| La simulation de sensibilité du critère : quinze minutes de calcul pour 2 400 comparaisons | lancée en arrière-plan ; le second regard (Brier) vectorise le bootstrap et rend en quelques secondes |



### 3 h 30 – 4 h 10 : un 1,00 qui n'est pas un gain, et quatre regards sur les données
- **Les symétries** (`nuit_symetries.png`, R940–R963). Décrire chaque tuile sous ses huit orientations donne 1,00 à la classe par lot. Nous ne l'annonçons pas comme un gain : les deux coquillages lus faux étaient à 0,47 et 0,46, ils passent à 0,51 et 0,56, et la probabilité moyenne du bon taxon ne bouge pas (0,800 → 0,804). La contre-épreuve écrite avant (dix écarts de Brier, par grossissement) donne quatre écarts favorables sur dix et aucun net : piste arrêtée, référence gardée. Le contrôle sur le jeu du jury redonne les mêmes taxons ; seul 20_6 passe juste sous le seuil à l'ordre (0,72 → 0,69).
- **D'où vient la variance** (`nuit_variance.png`). La taxonomie pèse moins d'un dixième de ce qui distingue deux tuiles ; plus de huit dixièmes se jouent à l'intérieur d'un coquillage. La description voit des ordres, pas un niveau « classe ». Le lot marque à ×500 et ×1500, pas à ×200 : nous avions écrit l'inverse pour ces deux-là.
- **Les compteurs finaux.** 963 résultats, 898 comparaisons appariées, 51 écarts nets, tous défavorables. La diapo « Choix du modèle » le dit, et dit aussi la limite : avec 27 coquillages, notre critère ne pouvait pas déclarer un gain. La note orale de cette diapo a changé : à relire par l'équipe.
- **Les votes image par image** (`nuit_votes.png`). Deux sortes d'erreurs : à la classe des pile-ou-face (la moitié des images pour, la moitié contre), à l'ordre des erreurs franches (80 % des images de 20_4 disent « ormeau »). Plus d'images du même coquillage peut aider les premières, pas les secondes.
- **Combien de coquillages pour trancher** (`nuit_acquisition.png`). Simulation : pour qu'une option qui corrige toutes les erreurs soit déclarée nettement meilleure dans 95 % des tirages, il faut un jeu quatre fois plus grand à la classe, trois fois à l'ordre ; le double pour une option qui en corrige la moitié. Hypothèses favorables, dites sur la figure.
- **Combien d'images par coquillage** (`nuit_images.png`, `nuit_images_jury.png`). Avec neuf images, trois coquillages sur quatre gardent leur réponse ; avec une seule, un sur cinq. Les hésitants ne se stabilisent jamais, et leur marge le dit d'avance. Sur le jeu du jury, les cinq réponses sont retrouvées dans au moins 98 % des tirages de neuf images ; 20_6 reste le plus partagé (un tiers de ses images contre). Stable ne veut pas dire juste : nos erreurs d'ordre sont stables.

| Problème (3 h 30 – 4 h 10) | Solution |
| --- | --- |
| Un score parfait (1,00 à la classe) obtenu par deux probabilités qui franchissent 0,50 | lu comme un franchissement de seuil : contre-épreuve écrite avant, écart de Brier, contrôle sur le jury ; non présenté comme un gain |
| Du code Python écrit depuis un script en ligne : la séquence « barre oblique inverse, n » devient un vrai saut de ligne et casse le fichier (quatre fois) | écrire le code dans un fichier temporaire, ou construire le caractère autrement ; vérifier la syntaxe avant tout commit |
| À l'ordre, cinq coquillages (lot 11) sont lus mais pas notés par le juge : un premier tableau les comptait comme « faux » | lecture de la colonne « évalué » des prédictions de référence ; 19 coquillages notés, comme partout ailleurs |
| Stabilité « à quinze images » en partie mécanique pour un coquillage qui en a 15 à 27 | dit dans SYNTHESE et DECISIONS ; la lecture retenue s'arrête à neuf images |


### 4 h 10 – 5 h, puis reprise à 11 h : relire ses propres phrases
- **Le fil des essais** (`nuit_fil.png`). Depuis que la référence et le critère sont fixés (vendredi 18 h), 128 essais par niveau : 27 font mieux sur le papier à la classe, 6 à l'ordre, aucun avec un écart net. C'est la réponse à « pourquoi ne pas avoir pris le meilleur score ».
- **Quelles images votent le mieux** (`nuit_quelles_images.png`). À coquillage égal, ni la netteté ni la luminosité d'une image ne la font mieux voter. Refaire les images « ratées » n'est pas la consigne à donner ; le ×200 vote un peu mieux à la classe, c'est tout.
- **Que vaut une probabilité** (`nuit_calibration.png`). À la classe le modèle est trop prudent (0,65 affiché, juste 87 fois sur 100) ; à l'ordre rien de tranché, et des erreurs franches au-dessus de 0,9. Pas de recalibrage : ce serait régler sur les lots de test.
- **D'où vient cette prudence** (`nuit_reunion.png`). De la règle qui réunit les images d'un coquillage. Relecture d'essais de vendredi (R701–R711) : médiane ou moyenne géométrique mettent la confiance au niveau à la classe, mais rendent le modèle trop sûr de lui à l'ordre (4_4 et 20_4 lus faux à 0,97 et plus). La moyenne des probabilités garde les erreurs d'ordre entre 0,5 et 0,8, là où l'abstention les arrête : nous la gardons, et nous savons maintenant pourquoi.
- **Une phrase fausse, corrigée.** En cherchant cette explication, nous avons vu que « aucune option n'est meilleure aux deux niveaux » (score de Brier) était inexact : une option sur 190 l'est, le vote des images, avec les mêmes réponses que la référence. Le hasard en donne 0,8 : ce n'est pas un signal, et la règle écrite avant portait sur une famille d'options. Mais la phrase était fausse telle qu'écrite ; elle est corrigée dans SYNTHESE, la diapo, les questions et les carnets.
- **Interruption.** La session s'est arrêtée avant 5 h (limite d'usage) et a repris à 11 h sur l'état du dépôt. Rien n'était en cours sur Onyxia. Deck : 63 diapos. RESULTS inchangé (R963).

| Problème (4 h 10 – 11 h) | Solution |
| --- | --- |
| Deux affirmations écrites de mémoire se sont révélées fausses (« référence fixée à 15 h sur une règle écrite », « aucune option meilleure aux deux niveaux ») | chaque phrase chiffrée ou datée est revérifiée sur DECISIONS ou sur les fichiers avant d'aller dans une diapo ; correction notée par une ligne ajoutée, jamais en réécrivant l'ancienne |
| Une figure périmée dans le deck (lot et taxon : 142 essais sur 189 au lieu de 149 sur 198) | trouvée en régénérant toutes les figures d'un coup ; à refaire après chaque ajout dans RESULTS |
| Un premier décompte donnait « 208 options » évaluées aux deux niveaux : des doublons dans la jointure | recompté sans doublon : 190 options, 21 nettement meilleures à la classe, 7 à l'ordre, une aux deux |
| Après un aller-retour par la remise de git, les fichiers de travail repassent en fins de ligne Windows : la diapo publiée ne serait plus identique à celle du dépôt | fins de ligne remises avant publication ; l'état en ligne a été comparé au dépôt, fichier par fichier, avant de publier |

- **Lequel rendre : référence ou durci ?** (samedi 11 h, à la demande de l'équipe : « prends le meilleur »). Le durci n'est meilleur que sur des images surexposées. Critère écrit avant de regarder : plus d'un quart d'images d'un coquillage du jury au-dessus de notre plage de luminosité. Aucun coquillage ne le remplit (`reports/exposition_jury.csv`) : le pipeline rendu reste celui de la référence, le durci reste la recommandation d'atelier.
- **Un second deck, pour le point d’étape de samedi 14 h** (non noté, à la demande de l’équipe : « une présentation juste sur l’exploration des données »). Quinze diapos tirées des figures existantes, sans aucun score de modèle : le jeu, le piège « un lot, un ordre », le microscope (galerie, nuancier, prise de vue, variance), ce qui se voit sans étiquette (carte, ressemblances, deux arbres), les deux signatures physiques (spectre de texture, réflectance), le jury, le bilan. Source : `scripts/diapo_explo.py` → `reports/diapo_explo/` ; aperçu avec `NACRE_DECK=reports/diapo_explo python scripts/apercu_diapo.py <dossier>`. Le deck du pitch n’est pas touché.

### Samedi 11 h – 14 h : changer de structure, trois fois

Demande de l'équipe : « une autre approche, structure libre, qui peut donner de meilleurs résultats ». Jusqu'ici, tout ce que nous avions essayé gardait la même charpente : une description gelée, puis un classifieur. Nous en avons changé trois fois, avec une règle écrite avant (DECISIONS, sam 11 h 14) : lire d'abord les cinq coquillages qui résistent, et ne remplacer la référence que sur un écart apparié net.

- **Second ordre** : décrire une tuile par la covariance de ses motifs plutôt que par leur moyenne (R964 à R975). Un coquillage franchit le seuil à la classe (10_1 : 0,47 → 0,56), rien ne bouge à l'ordre. Écartée.
- **Épisodes entre lots** : apprendre une projection qui rapproche un même taxon d'un lot à l'autre (R976 à R983). Par lot, la meilleure lecture de la journée (ordre 0,90, 4_4 corrigé). Par coquillage, l'ordre tombe à 0,71 : les cinq Veneroida, tous du lot 11, sont perdus. Une retouche, annoncée comme la seule, ne tient pas son critère (R984 à R987). Arrêtée.
- **Réseau entraîné** : les deux derniers blocs de DINOv2-B entraînés à chaque pli, sur Onyxia, une heure par niveau (R988, R989). Exactement les réponses de la référence, erreurs comprises, avec des probabilités moins sûres. Écarté. Colab n'a pas servi : un entraînement plus profond aurait demandé de sortir les images d'Onyxia, pour un manque qui est dans les données.
- **Ce qui a guidé le choix.** Quatre structures, les mêmes cinq coquillages : la limite n'est pas le modèle. Figure `nuit_approches.png`, section de SYNTHESE « Samedi : trois approches d'une autre structure ».

| Problème (11 h – 14 h) | Solution |
| --- | --- |
| Les épisodes semblaient gagner (ordre par lot 0,90) | lus aussi par coquillage : 0,71, nettement moins bien ; un gain sur un découpage peut cacher une perte sur l'autre, nous lisons désormais les deux |
| Tentation de retoucher une approche jusqu'à ce qu'elle passe | une seule retouche, annoncée avant avec son critère ; critère non rempli, pas de troisième version |
| Un entraînement d'une heure par niveau, sans carte graphique | jetons de l'avant-dernier bloc mis en cache une fois, seuls deux blocs repassent ; file d'attente sur Onyxia qui pousse elle-même ses lignes |
| Lire un résultat en cherchant ce qui arrange | `scripts/lire_approches.py` imprime toujours dans le même ordre : coquillages surveillés, écart apparié, Brier |

### Samedi 14 h – 14 h 30 : le témoin, les images de 20_3, et ce que le jury regarde

- **Témoin du réseau entraîné** (R990, R991) : la même chaîne avec les blocs gelés, tête seule, donne 0,81 à la classe et 0,85 à l'ordre. Entraîner les deux blocs regagne quatre coquillages à la classe, rien à l'ordre : de quoi rejoindre la référence, pas la dépasser. La figure `nuit_approches.png` porte cette ligne ; elle est en annexe du deck (« Trois autres structures : les mêmes coquillages résistent »).
- **Images de 20_3 renvoyées par les organisateurs.** Les six images macro illisibles (204 à 209) sont lisibles et réintégrées sur Onyxia : c'est la pose à 60°, 20_3 passe d'une pose à sept. Son indice d'iridescence passe de 1,66 à 1,63 ; le seuil de la règle (4,33) avait été fixé sans lui et ne bouge pas. `scripts/onyxia.sh identifier` relancé : les cinq réponses rendues sont inchangées (`reports/reponse_jury.csv`). Les images micro renvoyées sont identiques à celles que nous avions (15 fichiers sur 15, même MD5) : rien à refaire.
- **Compteurs à jour** dans SYNTHESE, PIPELINE, les questions du pitch et les diapos : 991 résultats, 926 comparaisons appariées, 52 écarts nets, tous défavorables.
- **Ce que le jury regarde** (appel de samedi, noté dans `memory/CONTEXT.md`) : pas de métrique en formule ; l'approche, la façon de répondre aux questions, et surtout la qualité de la présentation. Un modèle clair et bien présenté vaut mieux qu'un montage complexe.
- **Ce qui a guidé le choix.** Les trois approches de la journée et ce retour du jury vont dans le même sens : nous gardons le modèle simple, et le temps qui reste va à la clarté du pitch, pas à un essai de plus.

| Problème (14 h – 14 h 30) | Solution |
| --- | --- |
| Six images macro de 20_3 illisibles depuis le début | renvoyées par les organisateurs, téléchargées sur Onyxia seulement, originaux illisibles gardés à part ; chaîne macro relancée, réponse rendue vérifiée inchangée |
| Risque de régler quelque chose sur 20_3 en le recalculant | seuil d'iridescence lu dans le modèle sauvé, fixé sans 20_3 ni 20_6 ; seule la valeur affichée change (1,7 → 1,6) |
| 20_3 est à la fois dans le jeu du jury (micro) et étiqueté en macro | il reste un contrôle, non ajouté à l'entraînement tant que les organisateurs ne disent pas le contraire |

### Samedi 14 h 40 : montrer le modèle avant de le défendre

Relecture des 17 diapos avec les critères du jury en tête. Le déroulé expliquait comment nous mesurons, ce que nous obtenons et pourquoi nous n'avons pas changé de modèle, mais le modèle lui-même tenait en une ligne. Nouvelle diapo principale, « Tout le modèle en quatre étapes » : 16 tuiles par image, 768 nombres par tuile (réseau gelé), un classifieur linéaire par niveau, une réponse qui s'arrête quand elle hésite. Le pitch passe de 17 à 18 diapos et de 9 min 10 à 9 min 35, après avoir raccourci les notes de deux diapos voisines.

- **Ce qui a guidé le choix.** Un jury retient un modèle qu'il peut redire en une phrase. Les 926 comparaisons n'ont de sens qu'une fois la référence comprise.

### Samedi 14 h 40 – 15 h : le jeu du jury peut servir ; ce qu'il apporte vraiment

Deux précisions de l'équipe : le gel des expériences est dimanche à 10 h (et non samedi 19 h comme l'écrivait CLAUDE.md), et le jeu du jury peut être utilisé, les organisateurs le savent. Avant de s'en servir, nous avons regardé ce qu'il contient : aucune étiquette, sauf 20_3. « Utiliser tout » veut donc dire un coquillage étiqueté de plus.

- **Mesure** (R992 à R995, règle écrite avant) : avec 20_3 dans l'apprentissage, aucune réponse ne change sur les 27 autres coquillages ; les probabilités d'ordre sont un peu moins bonnes (Brier +0,014, net). 20_3 lui-même reste lu comme un ormeau, même avec l'autre Trochida de son lot dans l'apprentissage.
- **Décision** : le modèle livré reste appris sur 27 coquillages ; 20_3 reste le contrôle à l'aveugle où la réflectance corrige la micro.
- **Ce qui a guidé le choix.** La règle écrite avant donnait l'avantage à l'ajout (plus de données par défaut) ; c'est la mesure qui l'a refusé. Et un Trochida dont la surface se lit comme un ormeau est une information sur les données, pas un exemple à faire apprendre de force.

| Problème (14 h 40 – 15 h) | Solution |
| --- | --- |
| « Utiliser les données du jury » sans étiquettes | compter d'abord : un seul coquillage étiqueté ; les pseudo-étiquettes écartées par écrit, avec la raison |
| Le score par lot baisse à 28 coquillages (0,85 → 0,81) | lu sur les 27 communs : aucune réponse ne change ; la baisse vient de 20_3 lui-même, ajouté aux erreurs |
| Une date de gel fausse dans les règles du dépôt | corrigée dans CLAUDE.md et CONTEXT, avec la trace de l'ancienne valeur |

### Samedi 14 h 45 – 15 h : « nouveau taxon possible », et le rapport des règles de décision

Deux demandes de l'équipe, liées : une sortie qui signale un taxon absent de nos données (le jury insiste sur la robustesse et la généralisation), et un document qui réunit toutes les règles de décision pour vérifier qu'elles ont du sens et qu'il n'y a pas de surapprentissage caché.

- **La sortie.** Règle écrite avant : « possible » si le coquillage est plus isolé que 90 % de la référence, ou si un niveau ne garde aucun taxon. Mesure : chaque taxon retiré à son tour. À l'ordre, 0 alerte à tort sur 19, mais 2 taxons nouveaux signalés sur 27. L'alerte voit un matériau différent (l'anomie, l'huître), pas un taxon voisin.
- **Sur le jeu du jury**, seul 20_3 est signalé, par le désaccord entre micro et réflectance. Les cinq réponses ne changent pas.
- **Le rapport** : `reports/DECISION_REPORT.md`. Douze règles du modèle rendu, classées solide, à dire avec sa limite, ou fragile ; les règles de méthode ; sept endroits où le surapprentissage pourrait se cacher, avec ce qui protège et ce qui reste.
- **Ce qui a guidé le choix.** Nous attendions une détection partielle et l'avions écrit. Le résultat est plus faible encore. Plutôt que de chercher un meilleur détecteur sur les mêmes 27 coquillages, ce qui reviendrait à le régler sur son propre banc, nous gardons la colonne comme garde-fou et nous disons la limite.

| Problème (15 h – 15 h 45) | Solution |
| --- | --- |
| Deux coquillages du jury ont des voisins de leur propre lot dans la référence | rang calculé sur la ressemblance hors de leur lot, comme pour la référence ; corrigé avant de regarder les rangs |
| Un détecteur qui ne détecte pas | dit comme une limite, chiffrée ; pas de second détecteur réglé sur le même banc |
| Des règles dispersées dans le code et le journal | un seul document, avec pour chaque valeur son origine et un verdict |

### Samedi 15 h 36 : la limite « taxon jamais vu » entre dans le pitch

L'équipe a choisi de la dire plutôt que de la garder pour les questions. Une ligne s'ajoute aux « Limites assumées » de la dernière diapo (« Taxon jamais vu : signalé 2 fois sur 27 à l'ordre ») et une phrase aux notes. Le pitch passe de 9 min 35 s à 9 min 45 s. Ce qui a guidé le choix : le jury insiste sur la robustesse ; donner soi-même le chiffre mesuré vaut mieux que le laisser découvrir. Deck republié (version 1796481367-9fbc), toujours privé.

### Samedi 15 h 50 : le pitch refait, un plan et une idée par diapo

Retour de l'équipe sur le deck : trop d'informations par diapo, on s'y perd. Demande : une structure claire avec un plan, chaque choix, le modèle exact, les résultats ; un public pas forcément familier ; le sujet rappelé en une phrase (d'autres équipes l'auront présenté) ; les réponses aux six questions dites explicitement ; les découvertes majeures, utiles aux chercheurs.

- **Nouveau fil, 17 diapos, 8 min 55 s** : couverture ; le sujet en une phrase ; le plan ; puis cinq temps annoncés. 1. Les données (27 coquillages, 13 lots). 2. Nos quatre choix, sur le même gabarit « le problème, notre choix, ce que ça change » : se noter par lot, ne rien entraîner de lourd, savoir s'arrêter, la réflectance en contrôle. 3. Le modèle exact, les résultats, les cinq réponses au jury, la démo. 4. Les six questions, deux diapos de trois réponses. 5. Pour les chercheurs : trois découvertes, quatre conseils d'acquisition, puis les limites.
- **Rien n'est supprimé** : les anciennes diapos du fil passent dans une annexe « le détail du pitch », pour les questions.
- **Ce qui a guidé le choix.** Le jury a dit que la clarté de la présentation compte le plus ; un public non spécialiste retient une idée par diapo. D'où un chiffre par carte, un vocabulaire courant (« marge d'erreur », « microscope », « animal ») et les sources reléguées en pied de diapo. Aucun chiffre nouveau.

| Problème | Solution |
| --- | --- |
| Des diapos denses, sans plan visible | une diapo de plan, et le numéro du temps en tête de chaque diapo |
| Les choix dispersés dans plusieurs diapos | quatre diapos « choix », toutes sur le même gabarit |
| Les six réponses dans un tableau serré | deux diapos, trois cartes chacune : question, réponse, preuve |
| Rien pour les chercheurs en tant que tel | une diapo « trois découvertes » et une diapo « quatre conseils d'acquisition » |

Deck republié (version 1796482227-0408), toujours privé. Génération : notes dans `reports/diapo/notes.txt`, mise en forme par `scripts/diapo_typo.py`.

### Samedi 16 h – 16 h 28 : le pitch repart de zéro, en LaTeX Beamer

Le deck refait à 15 h 50 n'a pas convaincu l'équipe : allure pas assez professionnelle, pas assez de figures, fond trop simplifié, raisonnement invisible. Décision de l'équipe : tout supprimer et recommencer ensemble, en LaTeX pour Overleaf, avec la structure d'un papier de recherche.

- **Suppression** : le deck du pitch en ligne et `reports/diapo` (git garde l'historique, dernier état au commit fc651f4). Le deck d'exploration et `reports/figures` restent ; `pitch_questions.md` est déplacé dans `reports/`.
- **Cadrage par questions** (treize réponses, consignées dans DECISIONS) : plan de papier avec le raisonnement dans chaque partie ; termes techniques expliqués une fois ; Metropolis sobre avec une touche nacre ; 12 à 14 diapos ; démo en captures ; six questions en pastilles Q1 à Q6 plus un tableau ; graphiques refaits en vectoriel ; schéma d'architecture avec de vraies images ; impasses montrées dans le raisonnement.
- **Premier jet** dans `pitch/` : thème `nacre.sty`, titre, plan, et trois diapos types (le problème avec les deux nacres au microscope, l'architecture en TikZ, les scores par niveau). Chaque diapo de fond se termine par la même bande : constat, choix, vérification.
- **Ce qui a guidé le choix.** Deux decks rejetés coup sur coup : cette fois on valide l'allure et le plan sur un échantillon avant d'écrire le reste.

| Problème | Solution |
| --- | --- |
| MiKTeX voulait télécharger des paquets manquants ; l'équipe a refusé tout téléchargement | compilation avec `--disable-installer` ; Fira Sans seulement si le paquet est là (Overleaf), Helvetica sinon |
| Un test lancé sans cette option a installé un paquet (amscls) sans accord | signalé à l'équipe ; l'option est désormais systématique |
| Schéma d'architecture trop large, textes qui débordent en bas | blocs à largeur fixe, bande de raisonnement en trois colonnes, figures dimensionnées pour 90 mm de haut |


## Samedi 5 décembre, 16 h 35 – 17 h 15 : le diaporama Beamer complet, avec mise en œuvre, impacts et usage de l'IA

L'équipe a validé l'échantillon en ajoutant quatre demandes : dire comment la solution se met en œuvre pour de vrai, dire les impacts sociaux et environnementaux, montrer notre usage de l'IA (ce qu'elle a apporté, ce que nous avons fait de ses réponses), et appliquer une règle : une méthode bien plus sobre qui perd très peu doit être choisie. Puis déposer le projet sur Overleaf.

- **Quinze diapos de fond** dans `pitch/main.tex` (21 pages) : problème ; données et piège du lot ; architecture ; choix du modèle à score équivalent, le plus sobre ; scores ; abstention et confusions ; ce que le modèle regarde et grossissements ; réflectance ; coquillages du jury ; limites ; mise en œuvre ; impacts ; usage de l'IA ; réponses aux six questions ; conclusion.
- **Huit graphiques vectoriels** refaits depuis `reports/` (`scripts/figures_pitch.py`) : carte des coquillages par lot, effet du découpage du test, abstention, confusion à l'ordre, alternatives et leur coût, grossissements, courbe d'apprentissage, iridescence. Images : votes par tuile, bandes de réflectance du jury, capture de la démo.
- **La règle de sobriété** est écrite comme ce qu'elle a été : le critère qui départage des options que le juge ne distingue pas. Le modèle rendu ne change pas ; la tuile réduite (calcul divisé par 3,6) est annoncée comme prochaine étape.
- **Overleaf** : projet « Identifier l'origine biologique d'une nacre par l'image » créé par import du zip dans le compte de l'équipe, compile en pdfLaTeX avec Fira Sans.

| Problème | Solution |
| --- | --- |
| Étiquettes qui se chevauchent sur quatre graphiques | chaque figure rendue en image et relue avant d'entrer dans une diapo |
| `\color` en tête de cellule décale la ligne d'un tableau | `\textcolor` (qui ouvre le paragraphe) ; cellules alignées à gauche |
| Avec Fira Sans (Overleaf) quatre diapos dépassaient de 1 à 1,5 mm | figures un peu réduites ; reste un avertissement de 1 mm sans effet visible sur l'architecture |
| Césures dans les blocs étroits du schéma de mise en œuvre | style TikZ sans césure, textes raccourcis |

## Samedi 5 décembre, vers 17 h 46 : le jeu de test ne contient aucun taxon nouveau

Réponse des organisateurs, relayée par l'équipe : les taxons du jeu de test sont tous représentés dans l'apprentissage, « pas d'ordre, de genre ou de classe jamais vu ».

- **Ce que cela contredisait chez nous.** Pour 20_3, la micro tranchait Lepetellida, la réflectance l'écartait, et le pipeline concluait « aucun ordre connu ne convient », avec l'alerte « nouveau taxon possible ». Or ce cas ne peut pas se produire dans ce jeu.
- **Ce que nous avons fait.** Un mode « monde clos » (`--monde-clos`), écrit avant de regarder la sortie : quand un niveau ne garde aucun taxon, on prend les taxons connus qui descendent du taxon retenu et que la réflectance n'écarte pas ; un seul restant est rendu « déduit par élimination », sans descendre plus bas. Par défaut le pipeline reste en monde ouvert, parce qu'en atelier un taxon nouveau reste possible.
- **Résultat.** Quatre réponses inchangées ; 20_3 passe de « Gastéropode » à « Gastéropode > Trochida ». Son étiquette (Monodonta, un Trochida) le confirme après coup.
- **Ce qui a guidé le choix.** Ne pas contredire l'énoncé, sans pour autant affaiblir l'alerte pour l'usage réel ; dire que la déduction n'est pas couverte par la garantie à 90 %.

| Problème | Solution |
| --- | --- |
| Nous connaissons l'étiquette de 20_3 : la règle pourrait sembler écrite pour elle | règle écrite dans DECISIONS avant de lancer, justifiée par le seul message des organisateurs ; l'étiquette ne sert que de contrôle |
| La démo publiée montre encore l'ancienne réponse de 20_3 | à reconstruire et republier (décision de l'équipe) |

## Samedi 5 décembre, 18 h : le diaporama recentré sur la méthode

Retour de l'équipe sur le diaporama : préférer les histogrammes aux graphiques à points, mettre la comparaison des réseaux en annexe, et donner plus de place à la méthode, avec plus de précision sur chaque choix.

- **Ce que nous avons fait.** Tous les graphiques à points et intervalles sont redessinés en barres, l'intervalle à 95 % posé sur la barre. La partie Méthode passe de deux à trois diapos : l'architecture, puis deux tableaux « notre choix, et pourquoi / comparé à », l'un pour décrire l'image, l'autre pour décider. Chacun est accompagné d'un graphique en barres tiré du registre : la couche du réseau (six profondeurs) et le classifieur (six méthodes sur les mêmes vecteurs). La comparaison des réseaux devient l'annexe A ; une annexe B donne les taxons appris, les seuils et la couverture par niveau.
- **Ce qui a guidé le choix.** Le jury note l'analyse des choix : mieux vaut montrer pourquoi chaque étape est ce qu'elle est que défiler des noms de réseaux. Les annexes restent prêtes pour les questions.
- **Source.** `reports/PIPELINE.md` pour les raisons, `memory/RESULTS.md` pour les chiffres ; aucune expérience nouvelle.

| Problème | Solution |
| --- | --- |
| Sur Overleaf (Fira Sans, lignes plus hautes), trois pages débordaient alors que la compilation locale passait | figures et tableaux resserrés, puis journal de compilation relu sur Overleaf après rechargement de la page |
| L'onglet Overleaf en arrière-plan gardait l'ancien journal de compilation | recharger le projet force une compilation fraîche |

## Samedi 5 décembre, vers 18 h 22 : les taxons à un seul coquillage

Question de l'équipe : la règle des 3 coquillages vaut-elle à l'inférence, alors que beaucoup de taxons n'ont qu'un coquillage ?

- **Constat.** Oui, par construction : la même fonction filtre les taxons pour le juge et pour le modèle rendu. Le modèle ne connaît que 4 ordres sur 7 ; Unionoida, Ostreida et Pectinida (un coquillage chacun) ne peuvent jamais être rendus, et Veneroida (un seul lot) n'a jamais été vérifié sur un lot inconnu. Or les organisateurs disent que les taxons du test sont « représentés » dans l'apprentissage, ce qui peut inclure ces trois-là.
- **Idée de l'équipe.** Inclure tout le monde, même avec un seul exemple. Baisser le seuil ou passer par un arbre de décision ferait apprendre le lot ; nous avons mesuré à la place un second canal par ressemblance.
- **Mesure.** Un taxon bien fourni est réduit à un seul coquillage pris dans un autre lot : il est retrouvé parmi les 3 plus proches voisins dans 0,79 des cas [0,63–0,91] à l'ordre, contre 0,14 au hasard. Un taxon rare entre à tort dans 0,13 des cas, soit le niveau du hasard.
- **Décision.** Règle écrite avant : le canal est retenu, comme liste de taxons rares à ne pas exclure, jamais comme décision. Sur les cinq coquillages du jury il n'ajoute aucun candidat : les réponses rendues ne changent pas.

| Problème | Solution |
| --- | --- |
| En mode monde clos, l'alerte « taxon nouveau » avait été mise à « sans objet », alors qu'elle rattrapait 2 des 3 coquillages isolés | à rétablir sous une forme adaptée (taxon présent mais non appris) : décision de l'équipe |

## Samedi 5 décembre, vers 18 h 35 : une classe « taxon_rare » apprise ?

Demande de l'équipe : ajouter une catégorie « taxon_rare » (les taxons de moins de 3 coquillages regroupés), voir si elle est pertinente aux autres niveaux et si elle fragilise le modèle.

- **Mesure, par lot.** À l'ordre, les coquillages des ordres appris gardent exactement leur lecture, mais un seul coquillage rare sur trois est reconnu. À la famille, deux sur quatre. Au genre, trois sur quatre, au prix d'un coquillage juste perdu (4_3). La confiance sur les taxons appris baisse un peu partout (de 0,03 à 0,07).
- **Décision.** Règle écrite avant : aucune perte et un rappel d'au moins 0,50. Ordre et genre ne la remplissent pas ; la famille tout juste, sans gain net. Le modèle rendu ne change pas ; les taxons rares restent traités par ressemblance.
- **Ce qui a guidé le choix.** Une classe faite de taxons sans rapport entre eux n'a pas de signature commune : elle apprend surtout ce qui n'est ni un ormeau ni une huître perlière.

## Samedi 5 décembre, vers 18 h 43 : 90 %, est-ce trop prudent ?

Demande de l'équipe : balayer la garantie par paliers de 5 % pour trancher un maximum de coquillages en gardant une bonne précision.

- **Mesure.** À l'ordre, 90 % tranche 8 coquillages sur 19 (7 justes). À 75 %, 15 sont tranchés dont 14 justes, et 4 restent sans réponse ; de bout en bout, 12 réponses justes jusqu'à l'ordre au lieu de 7, avec la même unique erreur (20_4).
- **Le piège.** La courbe n'est pas régulière : 85 % et 80 % font pire que 90 % (3 puis 2 erreurs tranchées). Le bon palier commence à 75 % et tient jusqu'à 65 %.
- **Décision.** Règle écrite avant : changer seulement si les deux paliers voisins ne font pas nettement pire. Celui du dessus fait pire, donc rien n'est changé d'office ; l'équipe décide.

## Samedi 5 décembre, vers 18 h 55 : la catégorie taxon_rare et les cinq Veneroida du même lot

- **Catégorie taxon_rare.** Demande de l'équipe : les taxons de moins de 3 coquillages vont dans une catégorie à part, non apprise. Quand un niveau ne garde aucun taxon appris et qu'un taxon rare existe sous le parent retenu, la réponse devient « parent > taxon_rare », avec les candidats classés par ressemblance. Sur le jeu du jury, les cinq réponses ne bougent pas : à 90 %, aucun niveau ne se retrouve vide.
- **Le problème des Veneroida.** Les 5 Veneroida viennent tous du lot 11. Le modèle rendu apprend cet ordre, mais le juge par lot ne peut pas le vérifier : sans le lot 11, il ne reste aucun Veneroida. On ne sait donc pas si le modèle a appris l'ordre ou le lot.
- **Solution : simuler la même situation ailleurs.** Banc « lot unique » : un taxon présent dans plusieurs lots n'est gardé que dans un seul lot à l'entraînement, et on teste sur un autre lot. Avec 3 ou 4 coquillages source (Pteriida), l'ordre est retrouvé 5 fois sur 7 (0,71 [0,43 – 1,00]). Avec un seul coquillage source, le rappel s'effondre.
- **Décision.** Règle écrite avant : sous 0,50, on ne tranche plus Veneroida seul. À 0,71, Veneroida reste tranché, et chaque réponse qui le cite porte la mention « appris sur le seul lot 11, non vérifié hors lot ». La même mention sort pour les deux espèces de Pinctada, chacune dans un seul lot.
- **Ce qui a guidé le choix.** On ne peut pas vérifier Veneroida directement ; on donne donc l'ordre de grandeur mesuré sur un cas voisin, et on écrit la limite dans la réponse elle-même.
- **Correction de l'équipe, peu après.** Pas de mention dans la réponse : la colonne `lot_unique` est retirée du pipeline, et la limite est dite sur la diapo des limites (« non vérifiés hors lot ; cas voisin : ordre retrouvé ailleurs 5 fois sur 7 »).

## Samedi 5 décembre, vers 19 h 19 : la garantie passe de 90 % à « 90 % à la classe, 75 % ensuite »

- **Décision de l'équipe.** 90 % tranchait trop peu : à l'ordre, 8 coquillages sur 19. L'équipe choisit 75 %.
- **Problème à 75 % partout.** Sur le jury, 20_6 (le coquillage de la démo) devient « indéterminé » : le seuil de la classe monte et il passe juste dessous. Trois réponses descendent jusqu'à l'espèce, jamais revendiquée. Et la catégorie taxon_rare s'ouvrirait à tort pour 4_1, 4_2 et 4_4.
- **Solution.** Garantie par niveau : 90 % à la classe, où une erreur fait tomber toute la suite, 75 % ensuite, et réponse arrêtée au genre. La catégorie taxon_rare ne s'ouvre plus que si un taxon rare est parmi les 3 plus proches voisins.
- **Mesure, sur les coquillages étiquetés.** Réponses justes jusqu'à l'ordre : 13 sur 19, contre 7 à 90 % partout et 12 à 75 % partout ; toujours une seule fausse (20_4).
- **Sur le jury.** Un seul changement : 16_1 descend de Bivalve jusqu'à Pinctada. 20_6 garde Haliotis.
- **Ce qu'il faut dire.** Le palier a été choisi après lecture du balayage sur nos 27 coquillages : la garantie de 75 % est indicative (couverture mesurée 0,74 à l'ordre, 0,69 à la famille et au genre).

## Samedi 5 décembre, vers 19 h 26 : la règle des 3 coquillages, testée de 1 à 6

- **Demande de l'équipe.** Traiter le seuil « un taxon est appris à partir de 3 coquillages » comme un hyperparamètre et tester 1 à 6. Le seuil est maintenant un paramètre du pipeline (`--min-ind`).
- **Mesure.** Les seuils 2, 4 et 5 donnent exactement les mêmes résultats que 3 : aucun taxon n'a 2 ou 4 coquillages. Le seuil 1 apprend tous les taxons : rien de gagné par lot, un coquillage juste perdu au genre (4_3), une confiance plus basse. Le seuil 6 retire Veneroida : 17 justes sur 19 à l'ordre au lieu de 16, 13 sur 13 à la famille au lieu de 11.
- **Ce que ça révèle.** Le levier n'est pas le nombre de coquillages mais Veneroida : appris sur un seul lot, il attire deux huîtres perlières du lot 4 (4_3, 4_4).
- **Décision.** Seuil 3 gardé. Le gain du seuil 6 tient à un ou deux coquillages, choisi sur les plis de test, et il interdirait de reconnaître un Veneroida alors que le jeu de test peut en contenir.

## Samedi 5 décembre, vers 19 h 30 : dire entre quoi le modèle hésite

- **Demande de l'équipe.** Quand la réponse s'arrête, préciser les candidats et leurs probabilités.
- **Solution.** Au premier niveau non tranché, la réponse cite les deux taxons les plus probables sous le taxon retenu (un troisième s'il dépasse 0,05), par exemple « ordre : Pteriida (0.55) ou Veneroida (0.30) ». C'est un affichage : aucune décision ne change.
- **Sur le jury.** Le champ est vide pour les cinq coquillages, tous tranchés avec le réglage actuel.

## Samedi 5 décembre, vers 19 h 38 : le diaporama prend l'allure d'un article

- **Demande de l'équipe.** Trop de texte à lire sur chaque diapo, trop de couleurs, pas assez « recherche » : garder les remarques pour l'oral, mettre des figures propres, titrées et numérotées.
- **Ce qui change.** Fond blanc, texte noir, un seul bleu foncé (le rouge sombre est réservé aux erreurs), police à empattements (Palatino) dans le texte et dans les figures. Chaque figure et chaque tableau porte une légende numérotée (« Figure 8. Balanced accuracy par niveau. »). Les bandes « constat, choix, vérification » ne sont plus affichées : elles restent dans le fichier comme notes de l'orateur. Les tableaux de méthode passent de phrases à quelques mots par case ; une phrase de conclusion par diapo.
- **Ce qui ne change pas.** Les 17 diapos, leur ordre, les chiffres et les deux annexes.


## Sam 5 déc., soir : le diaporama répond à la grille d'évaluation, ligne par ligne

L'équipe a transmis la grille du jury (présentation 5, technique 10, environnemental et social 5). Constat à la relecture du diaporama : trois lignes n'avaient pas de réponse visible. Le F1 et les taux d'erreur n'étaient affichés nulle part ; le nettoyage des données n'avait pas sa diapo ; les impacts n'avaient ni arbre de conséquences ni comparaison d'alternatives.

Ce qui change (aucun nouveau calcul, tous les chiffres viennent de RESULTS et de `reports/`) :
- chaque diapo porte en pied de page la ligne de la grille à laquelle elle répond (`\critere{}` dans `nacre.sty`) ;
- nouvelle diapo « nettoyer et comprendre les données » (incrustations, prise de vue, étiquettes, niveaux vides, WoRMS, matériau) ;
- diapo performance : tableau balanced accuracy, F1 macro, erreurs (R54, R56, R75, R77) ;
- nouvelle diapo « interface » (la fiche de réponse) ; le tableau du jury prend toute la largeur ;
- impacts en deux diapos, calquées sur la grille : mesurer (arbre de conséquences, cycle de vie) et comparer (alternatives plus sobres ; l'ancienne annexe A passe dans le corps) ;
- diapo IA en trois colonnes, dans les mots de la grille : utilisation, appropriation, ce qui est construit au-delà ;
- la dernière diapo est la grille elle-même, avec notre réponse et le numéro de diapo ; le plan et l'ancienne conclusion sont retirés. 19 diapos numérotées, une annexe.

Aussi : les identifiants de coquillages (20_3, 20_6…) ne sont plus affichés, remplacés par « Jury 1 » à « Jury 5 » (correspondance en commentaire dans `main.tex`).

À relire par l'équipe : la colonne « construit au-delà » de la diapo IA ; l'énergie reste un ordre de grandeur (150 W supposés), pas une mesure ; la capture de la démo montre encore l'ancien réglage (T58).


## Sam 5 déc., soir : diapos aérées

Demande de l'équipe : plus de diapos, moins de contenu sur chacune. Six diapos chargées sont séparées en deux : nettoyage (image masquée, puis étiquettes et référentiel), performance (figure, puis tableau F1 et erreurs), iridescence (les deux bandes, puis l'indice), poursuite (schéma, puis fait / maintien / à faire), impacts mesurés (arbre de conséquences, puis cycle de vie), alternatives (figure, puis tableau). 25 diapos numérotées, une annexe ; les numéros de la grille finale sont mis à jour. Aucun chiffre nouveau. L'équipe a validé la diapo IA telle quelle.


## Dim 6 déc., nuit : le modèle livré passe à 28 coquillages, et une interface

Session locale d'un membre de l'équipe avec l'assistant, sur un poste de travail, hors Onyxia. Ces lignes sont écrites à 5 h, après coup.

- **Ce qui a guidé.** 20_3 a maintenant ses images micro, ses images macro et sa taxonomie dans le jeu étiqueté. Le garder comme coquillage du jury ne se justifiait plus : il rejoint l'apprentissage, et le jury compte quatre coquillages.
- **Ce que nous avons refait.** Les descriptions des 996 images micro ont été recalculées sur le poste (1 h 50, sans carte graphique), puis le pipeline a été relancé tel quel. Les scores par lot retrouvent ceux de l'essai « plus20_3 » de samedi (R992 à R995) : ordre 0,81 sur 20 coquillages, aucune lecture changée sur les 27 autres.
- **Ce que cela change.** Le seuil de l'ordre descend de 0,41 à 0,36. Les quatre réponses du jury sont identiques. Pour 20_6, Trochida monte de 0,26 à 0,35 : un Trochida dont la surface se lit comme un ormeau rapproche les deux ordres.
- **Ce que nous disons.** Ce choix n'apporte aucun gain mesuré ; il revient sur la décision de samedi 14 h 58, prise sur un écart de Brier petit mais net. Nous le faisons par principe (toute donnée étiquetée sert à apprendre), pas pour un score.
- **Catégorie « taxon_rare » retirée.** Elle ne s'ouvrait pour aucun coquillage du jury et se serait ouverte à tort pour des huîtres perlières du lot 4. Un niveau sans taxon retenu passe par le monde clos ou s'arrête.
- **Interface.** Une page Streamlit rend la réponse rang par rang, avec l'arborescence, les probabilités, les seuils et les indicateurs de ressemblance. Elle donne les mêmes réponses que la ligne de commande.

Détail et chiffres : `memory/DECISIONS.md`, lignes du dimanche. À relire par l'équipe : le diaporama affiche encore les chiffres du modèle à 27.
