# Carnet data-juge

## État actuel (ven 4 déc. 19 h 20, heure de Paris)
T01–T14 et T18–T22 faits. Pipeline final sauvé (`modeles/nacre_micro.joblib`), prédiction du jury relançable sans réentraîner, synthèse des six questions : `reports/SYNTHESE.md`. Chemin de la nuit : `memory/JOURNAL-NUIT.md`, HISTORIQUE §9.

## Fonctions à appeler
- `nacre.data.charger_tableau(racine)` (une ligne par image), `table_individus(df)` (une ligne par coquillage), `python -m nacre.data.tableau --racine … --sortie …` (audit).
- `nacre.eval.evaluer(meta, X, individus, niveau, split)` puis `consigner(res, role, modalite, features, …)`. `split` : `ind`, `lot`, `image` (démo de fuite).
- `nacre.eval.classifieurs.CLASSIFIEURS`, `nacre.eval.comparer`, `permutation_labels`.
- `python -m nacre.eval.comparaisons` (T13), `python -m nacre.eval.figures` (carte des options, confusions) : en local, à partir de RESULTS et `reports/preds/`.
- `python -m nacre.eval.conforme --preds classe=R54 ordre=R56 …` (abstention), `python -m nacre.taxo.incoherences`, `python -m nacre.taxo.reponse` (réponse finale, en local), `python scripts/construire_demo.py`, `python scripts/diapo_typo.py` (notes + PITCH.md).
- `nacre.taxo.pipeline` : `entrainer` (étape Onyxia `modele`) et `predire` (étapes `identifier`, `demo <id_ind>` hors ligne) ; sorties `reports/predictions_jury.csv` (réponse rendue = `reponse_finale`), `reports/reponse_jury.csv`.
- `evaluer(…, part_train=0.5, graine_train=…)` : courbe d'apprentissage (une part des lots d'entraînement, test inchangé) ; `evaluer(…, min_ind=2)` pour la macro (5 coquillages).
- `python -m nacre.eval.douteux` : étiquettes douteuses (principe de cleanlab) sur `reports/preds/`.
- `nacre.taxo.ModeleHierarchique`, `nacre.taxo.nouveaute` ; `python -m nacre.micro.predire` (étape Onyxia `predire`).

## Pièges
- `espece` du tableau = épithète seule : le chargeur reconstruit le binôme.
- Par lot, un taxon d'un seul lot (Veneroida, lot 11) est entraîné mais pas compté.
- Espèces de Pinctada : une espèce = un lot, chiffre non interprétable.
- 20_3 : micro dans le jeu du jury, label connu par le tableau macro des étudiants (Trochida) : contrôle seulement.
- Dans les heredocs du terminal local, `\\n` devient un vrai saut de ligne : utiliser `chr(10)`.
- Les comparaisons (T13) ne prennent que la micro et écartent les notes « SONDE » et « une ligne par coquillage » : une note qui contient ces mots sort du tableau.
- `git pull` local refusé (« cannot lock ref ») si un `git fetch` tourne en même temps : relancer `git pull --rebase origin main`.
