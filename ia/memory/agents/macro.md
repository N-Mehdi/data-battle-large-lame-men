# Carnet macro

## État actuel (ven 4 déc. 19 h 20, heure de Paris)
Images réduites ×8 sur Onyxia (`~/work/cache/macro/reduit8`, `~/work/cache/jury/macro/reduit8`). Chaîne couleur-angle vérifiée ; indice d'iridescence et règle (seuil 4,33) dans le pipeline final. Question 3 chiffrée (`reports/macro_protocoles.csv`, SYNTHESE §3) : l'information est entre 30 et 60°, 40° et 50° suffisent. Réflectance passée par le juge : R467–R479 (5 coquillages, rien à apprendre par classifieur).

## Ce qu'on sait des images macro
- 5520 × 8288, RVB 8 bits, compressées (deflate ou LZW : `imagecodecs` nécessaire). 76 à 90 images par coquillage : 10 angles × 5 à 13 poses (1/2 à 1/160 s), ouvertures 5,6 / 6,3 / 7,1.
- Pièce sur tissu noir (trame visible aux poses longues). Reflets irisés surtout entre 30° et 70°.
- 6 images de 20_3 illisibles dans le zip d'origine (`Session_studio-204` à `209`). Renvoyées par les organisateurs sam 5 déc. (FileSender), remises en place sur Onyxia à 14 h : ce sont les poses de l'angle 60° ; indice de 20_3 1,66 → 1,63, rien d'autre ne change (DECISIONS sam 14h10).
- Certaines images sont en portrait : `couleur_angle.charger_alignees` les remet dans l'orientation majoritaire.
- 5 coquillages en entraînement (20_1 Ostreida, 20_2 Anomia, 20_3 Monodonta, 20_4 Calliostoma, 20_5 Haliotis tuberculata) + 20_6 dans le jeu du jury : analyse et démo, pas de classification évaluable.

## Fichiers clés
- `src/nacre/macro/reduire.py` (réduction, planches-contact) ; `src/nacre/macro/couleur_angle.py` : `radiances_coquillage(m, cache, poses=…)`, `indice_iridescence(lab, masque)`, CIELAB par angle, GIF.
- `src/nacre/macro/protocole.py` : protocoles réduits (angles × poses) ; figure seule en local : `python -m nacre.macro.protocole --figure-seule`.
- `src/nacre/macro/baseline.py` : T07 via le juge, lit `reports/macro_couleur_angle.csv`.
- Étapes Onyxia : `macro-reduire`, `macro-couleur`, `macro-protocole`, `macro-baseline`, `macro-demo`. Sorties : `reports/macro_couleur_angle.csv`, `reports/macro_protocoles.csv`, `reports/figures/macro_*`.
