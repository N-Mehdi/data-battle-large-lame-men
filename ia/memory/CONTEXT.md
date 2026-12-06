# Contexte (stable)

## Sujet
Identifier l'origine biologique (taxonomie) de nacres patrimoniales par imagerie non invasive.
Porteurs : laboratoire ETIS + Institut national du patrimoine (projet ORNEMents). Cible finale : un protocole utilisable en atelier de restauration.
Message des organisateurs : peu de données et taxonomie parfois incomplète, pensez robustesse.

## Données
- `Images/micro/lotXX_indY/` : plusieurs zones par individu, chacune à 3 grossissements (200x200, 200x500, 200x1500). TIFF. Ex. `P3g_13-1d_1_200x500.tif`.
- `Images/macro/lotXX_indY/` : 10 angles d'éclairage (0 à 90°), plusieurs temps de pose par angle, caméra fixe. Ex. `Session_studio-004.tif`.
- `Dataset_nacre.xlsx` (une ligne par image ; onglet « Dictionnaire ») : classe, ordre, famille, genre, espece (souvent « Inconnu »), lot, individu, piece, dossier, sous_dossier, nom_image, grossissement, vitesse_obturation_(s) (fraction « x/y »), angle_illumination, ouverture.
- Chemin d'une image : `Images / dossier / sous_dossier / nom_image`.
- Hiérarchie : lot (3–20) > individu (1–6) > pièce (a–f) > zone > image. Identifiant coquillage = (lot, individu) : au plus ~100 coquillages.
- Exemples vus : Gasteropode / Lepetellida / Haliotidae / Haliotis ; Bivalve / Ostreida / Inconnu.

## Structure réelle du zip (vue le 4 déc., remplace la section « Données » là où elles diffèrent)
`DataChallenge_Nacre/` (36,6 Go décompressé, 1 805 fichiers) : `Sujet DataChallengeNacre.pdf`, `Datachallenge.mp4` (0,2 Go), et deux jeux :
- `dataset_etudiants/` : `dataset_nacre_train.csv` (une ligne par image, avec labels), `dictionnaire.csv`, `micro/` (981 fichiers, 11,7 Go), `macro/` (413 fichiers, 16,9 Go).
- `dataset_jury/` : `dataset_nacre_test.csv` (**mêmes colonnes sans classe/ordre/famille/genre/espece**), `dictionnaire.csv`, `micro/` (258 fichiers, 3,1 Go), `macro/` (93 fichiers, 4,7 Go). → **Le jeu de test est fourni, sans labels** : on peut prédire dessus ; ne jamais s'en servir pour régler un modèle.
- Tableau en **CSV**, pas en xlsx. Chemin d'une image : `dossier/sous_dossier/nom_image` (pas de dossier `Images/`).
- Micro : `sous_dossier` = une zone, `lotXX_indY_pièce_zoneNN`, avec 3 images (200x200, 200x500, 200x1500). Pièces : a, b, c, ba, bb…
- Macro : `sous_dossier` = un individu (`lot20_indY`) ; **les 6 individus macro forment le lot 20** ; pièce toujours « a » ; angle 0 à 90° par pas de 10.
- Classe : Bivalve / Gasteropode.
- Sur Onyxia (service `nacre-donnees`, compte no0e) : zip et données extraites dans `~/work/donnees/` ; dépôt cloné dans `~/work/nacre`.

## Effectifs réels (comptés sur les CSV le 4 déc. ; à refaire proprement en T03)
- **Train micro : 981 images, 27 coquillages**, lots 3, 4, 7, 9, 10, 11, 12, 13, 15, 17, 18, 19, 20. **Test micro : 258 images, 5 coquillages**, lots 6, 14, 16, 20. Aucun coquillage commun ; **les lots 6, 14, 16 n'existent pas en train** → le test mesure la généralisation à des lots nouveaux : la validation par lot est la plus fidèle.
- **Train macro : 413 images, 5 coquillages (lot 20), 5 taxons différents** (Anomia, Calliostoma, Haliotis tuberculata, Monodonta, un Inconnu). **Test macro : 93 images, 1 coquillage.** → Un seul individu par taxon : pas de classification supervisée évaluable en macro ; la macro sert à l'analyse (courbes couleur-angle, question 3) et à la démo.
- Coquillages micro par taxon (lots entre crochets) :
  - Bivalve (15) : Pteriida/Pteriidae/Pinctada margaritifera 3 [9], Pinctada maxima 4 [4], Venerida/Veneridae 5 [11], Unionoida/Margaritifera margaritifera 1 [10], Ostreida 1 [20], Pectinida/Anomia 1 [20].
  - Gasteropode (12) : Lepetellida/Haliotis sp. 5 [3, 13, 17, 18], Haliotis tuberculata 1 [20], Trochida/famille inconnue 4 [7, 15, 19], Trochida/Trochus niloticus 1 [12], Trochida/Calliostoma 1 [20].
- **Taxon et lot presque confondus** : seuls Haliotis (4 lots) et Trochida inconnus (3 lots) couvrent plusieurs lots ; Veneridae, P. maxima et P. margaritifera tiennent chacun dans un seul lot. → Un bon score par individu peut venir du lot ; par lot, seuls classe et ordre (Pteriida 2 lots, Lepetellida 5, Trochida 5, Venerida 1 seul) sont évaluables.
- Niveaux avec ≥ 3 coquillages par catégorie : classe (15/12) ; ordre (Pteriida 7, Venerida 5, Lepetellida 6, Trochida 6, + 3 isolés) ; genre Pinctada 7 / Haliotis 6 ; espèce P. maxima 4 / P. margaritifera 3.

## Les 6 questions du sujet
1. Micro ou réflectance ? Complémentaires ?
2. Quels grossissements ?
3. Quelles images de réflectance (angles, poses) ?
4. Jusqu'à quel niveau taxonomique ? Catégories confondues ?
5. Incohérences dans la classification ?
6. Peu de données : comment être robuste ? Non supervisé ?

## Calendrier et format
- Ven 4 déc 18 h : données. Baseline honnête avant minuit.
- Critères de sélection connus depuis le 4 déc. (3 sur 5 portent sur l'analyse et le choix des modèles) : `docs/infos-evenement.md`.
- Sam 5 déc : modalités du vote du public (et grille complète ?) ; gel des expériences d'abord noté à 19 h, corrigé par l'équipe : dimanche 6 déc. à 10 h.
- Dim 6 déc : répétitions le matin, pré-jury 16 h, finale 18 h.
- Pitch : 10 min + 5 min de questions. Partage des données avec des outils d'IA autorisé.

## Réponses des organisateurs (ven. 4 déc.)
- **Jeu de test caché** : les modèles seront évalués dessus ; l'accès n'est pas garanti. → Prévoir un pipeline qu'un tiers peut relancer sur de nouvelles images (prédiction sans réentraînement) ; métriques encore à préciser par l'orga.
- **Lots** : coquillages rangés ensemble dans un musée ; le numéro de lot n'a pas de signification biologique. → Un lot peut quand même regrouper une seule espèce (rangement) : garder la validation par lot comme contrôle.
- **Zones micro** : choisies arbitrairement, là où l'image est la plus nette et où les motifs diffèrent. → Pas de position anatomique comparable d'un coquillage à l'autre : agréger les zones par individu, ne pas apparier les zones.
- **Micro et macro ne portent PAS sur les mêmes coquillages**, sauf le lot 20 (seul lot présent dans les deux). → Pas de fusion micro+macro par individu (hors lot 20) ; la question 1 (complémentarité) se traite en comparant les deux modalités séparément, et en fusion seulement sur le lot 20 ou au niveau du taxon.
- **Étiquettes jugées fiables** par l'orga (pas d'erreur de classement connue). Question 5 du sujet : chercher plutôt des taxons ambigus ou mal séparés que des erreurs.
- **Pas d'origine géographique** fournie (trop incertaine).
- **Pièces brutes**, juste essuyées au papier Kimtech ; aucune imitation ni pièce traitée.
- **Micro : une barre d'échelle est incrustée dans les images** ; taille du pixel en µm non fournie. → La lire pour calibrer µm/pixel par grossissement, et exclure les tuiles qui la contiennent (sinon le modèle peut apprendre la barre).
- **Macro : même appareil (Nikon D850) et mêmes conditions pour toutes les prises ; pas de charte de couleurs.** → Couleurs comparables entre prises, mais pas de calibration absolue.
- Données : un zip de 32,3 Go (`DataChallenge_Nacre.zip`), lien SwissTransfer valable jusqu'au dim. 6 déc.

## Critères du jury (appel du sam. 5 déc., vers 14 h, rapportés par l'équipe)
- Le jury évalue **en partie** avec les données du jury fournies. Savoir identifier de **nouveaux coquillages** est un plus (`python -m nacre.taxo.pipeline predire`).
- **Pas de métrique d'évaluation en formule.** Ce qui départage : l'approche et son affinage, la façon de répondre aux questions, le choix des questions traitées (certaines sont plus dures), et **surtout la qualité de la présentation**.
- Consigne de l'équipe : miser là-dessus. « Un modèle bien clair et bien présenté vaudra mieux qu'un truc hyper complexe. » → Le pitch montre un modèle simple, expliqué étape par étape (`reports/PIPELINE.md`) ; les essais écartés restent en annexe.
- **Jeu du jury utilisable (précisé par l'équipe, sam. 5 déc. vers 14 h 40)** : les organisateurs savent qu'ils l'ont envoyé, la note ne porte pas sur ce jeu, le but est une méthode solide. En pratique il n'apporte qu'un coquillage étiqueté (20_3, par le tableau macro) ; les quatre autres n'ont pas d'étiquette.
- **Images de 20_3 renvoyées par les organisateurs (sam. 5 déc.)** : les six images macro 204 à 209, illisibles dans l'archive, sont maintenant lisibles et réintégrées (pose à 60°) ; les images micro renvoyées sont identiques, octet pour octet, à celles du jeu du jury. Détail : DECISIONS, sam 13 h 50 à 14 h 25.

## Calcul
GPU sur Onyxia (SSP Cloud), location possible. Modèles en accès restreint à demander sur Hugging Face : DINOv3, SAM 3.

## Pièges connus
- Fuite entre images d'un même coquillage (pièces, zones, grossissements, angles, poses).
- Effet lot/session possiblement confondu avec le taxon : tester aussi une validation par lot.
- Classes à 1 individu : remonter au niveau supérieur. Seuil d'évaluation : ≥ 3 individus par taxon.
- Poses longues saturées : normaliser par le temps de pose ou fusionner.

- **Jeu de test sans taxon nouveau (organisateurs, 5 déc., relayé par l'équipe vers 17h43)** : « le jeu de test contient des taxons représentés dans les données d'entraînement, vous ne retrouverez pas d'ordre ou de genre ou de classe jamais vu ». Le mot « famille » n'est pas dans la phrase, « espèce » non plus.
