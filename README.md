# Nacre : identifier l'origine biologique d'une nacre par l'image

Data Challenge 2026, sujet ETIS / INP. À partir d'images microscopiques d'un coquillage (et, quand elles existent, d'images
macro sous dix angles d'éclairage), le modèle rend sa taxonomie rang par rang : classe, ordre, famille, genre.
Il s'arrête dès qu'il n'est plus assez sûr, et dit pourquoi.

## Démo en ligne, en un clic

**[Ouvrir la démo](https://claude.ai/artifact/68enLcHVfw1YsmnnfGtdM8)** : rien à installer.
Choisissez un coquillage du jury : la page montre ce que regarde le modèle au microscope, le test de la lumière (iridescence),
et la réponse qui descend rang par rang jusqu'à ce que le modèle doute. Les réponses sont celles calculées par le modèle sur les
vraies images ; la page les rejoue. Pour identifier vos propres images, lancer l'interface complète (plus bas).
Source de la page : [`docs/`](docs/) ; la même page est servie par GitHub Pages à l'adresse
https://n-mehdi.github.io/data-battle-large-lame-men/ une fois Pages activé (Settings, Pages, branche `main`, dossier `/docs`).

## Contenu

| Dossier | Rôle |
| --- | --- |
| `modeles/nacre_micro_28.joblib` | le modèle livré, appris sur 28 coquillages (996 images micro), et sa fiche `.json` |
| `src/nacre/` | le code : chargement des données, description des images, classifieur hiérarchique, règle de décision |
| `app/` | l'interface Streamlit |
| `docs/` | la démo en ligne (une page, aucune installation) |
| `slides/` | le diaporama du pitch (LaTeX) : version longue et version courte |
| `scripts/` | préparation des données et évaluation |
| `reports/macro_couleur_angle.csv` | indices d'iridescence des coquillages macro de référence (sert à fixer la règle macro) |
| `data/` | emplacement des données, à remplir (format décrit dans `data/README.md`) |
| `tests/` | tests automatiques |
| `ia/` | comment nous avons utilisé l'IA : consignes écrites, registres des décisions et des résultats, historique |

Les images et les caches ne sont pas dans le dépôt. Déposer les jeux `dataset_etudiants` et `dataset_jury` dans `data/` :
la disposition attendue est décrite dans [data/README.md](data/README.md).

**Coquillage 20_3 : à vérifier.** Il est étiqueté et le modèle a appris dessus. Avant de prédire ou de réentraîner,
vérifier qu'il est bien dans `dataset_etudiants` et qu'il n'est pas dans `dataset_jury` : voir [data/README.md](data/README.md).

## Installation

**1. Installer uv**, le gestionnaire de paquets et d'environnements Python utilisé par ce dépôt. À faire une seule fois
par machine ; passer cette étape si la commande `uv --version` répond déjà.

Sous Linux ou macOS :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Sous Windows (PowerShell) :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Ouvrir ensuite un nouveau terminal pour que la commande `uv` soit reconnue. Autres méthodes d'installation :
[documentation d'uv](https://docs.astral.sh/uv/getting-started/installation/).

**2. Installer le projet.** Depuis la racine du dépôt, cette commande crée l'environnement `.venv`, y installe
Python 3.13 et les dépendances aux versions verrouillées dans `uv.lock` (PyTorch en version processeur) :

```bash
uv sync
```

Le réseau de description (DINOv2 avec registres, version base, environ 350 Mo) est téléchargé depuis Hugging Face à la
première utilisation.

## Utiliser le modèle : l'interface

**Conseil :** dans l'interface, mettez en premier le coquillage 20_6. C'est le plus renseigné (images micro et macro),
donc celui qui donne les résultats les plus détaillés. Vous pouvez ensuite mettre les autres coquillages.

Cette commande lance l'interface Streamlit et affiche l'adresse à ouvrir dans le navigateur (par défaut
`http://localhost:8501`) :

```bash
uv run streamlit run app/app.py
```

1. Indiquer un dossier d'images ; `data/dataset_jury` est proposé par défaut. On peut aussi déposer un dossier dans la
   page : les fichiers sont alors copiés, ce qui est lent au-delà de quelques centaines de Mo (le jeu du jury pèse 7 Go).
   Format attendu : `micro/<coquillage>/*.tif`, éventuellement `macro/<coquillage>/*.tif`, et un tableau `.csv` avec une
   ligne par image (colonnes `lot`, `individu`, `dossier`, `sous_dossier`, `nom_image`, `grossissement`, et pour la macro
   `angle_illumination`, `vitesse_obturation_(s)`, `ouverture`). Sans tableau, chaque sous-dossier est lu comme un coquillage.
2. Cocher les coquillages à identifier, puis « Identifier ».
3. Lire la réponse : le chemin rendu, l'arborescence complète avec la probabilité de chaque taxon, et le détail rang par rang.

Décrire une image prend 6 à 7 secondes sur un processeur sans carte graphique. Les descriptions sont gardées en cache
dans `../app_travail/` : changer de réglage ensuite est immédiat.

## Utiliser le modèle : en ligne de commande

Cette commande identifie tous les coquillages de `data/dataset_jury` avec le modèle livré, sans rien réentraîner. Elle
lit les images micro, puis les images macro des coquillages qui en ont : elle calcule leur indice d'iridescence et
applique la règle macro à l'ordre. Elle écrit les réponses dans `sorties/` et garde les descriptions d'images dans
`cache/a_identifier` :

```bash
uv run python -m nacre.taxo.pipeline predire --modele modeles/nacre_micro_28.joblib \
    --racine data/dataset_jury --cache cache/a_identifier --monde-clos --sortie sorties/predictions.csv
```

La dernière ligne affichée avant le tableau dit quels coquillages ont été lus en macro, et la colonne `effet_macro` ce
que la macro a changé (« confirme », « précise », « contredit », ou « pas d'image macro »). Compter environ une seconde
et demie par image macro, la première fois.

- `--monde-clos` : le jeu ne contient aucun taxon nouveau ; quand un seul taxon connu reste possible, il est déduit par élimination.
- `--sans-macro` : réponse à partir des images micro seules.
- `--macro <tableau.csv>` : utiliser des indices d'iridescence déjà calculés (colonnes `id_ind`, `iridescence`) au lieu de
  lire les images.

## Réentraîner

Il faut le jeu `dataset_etudiants` fourni par les organisateurs, déposé dans `data/`. Trois commandes, dans l'ordre.

**1. Préparer le jeu à 28 coquillages.** Crée `data/etudiants_28` : des liens vers les images et un tableau complété par
les 15 images micro du coquillage 20_3. Vérifier d'abord que 20_3 est dans `dataset_etudiants` et pas dans
`dataset_jury` (voir [data/README.md](data/README.md)). Le dossier d'origine n'est pas modifié.

```bash
uv run python scripts/preparer_donnees.py data/dataset_etudiants data/etudiants_28
```

**2. Décrire les images micro.** Passe chaque image dans le réseau DINOv2 et garde le résultat dans `cache/`. Environ
1 h 50 sur 12 cœurs sans carte graphique ; à faire une seule fois.

```bash
uv run python -m nacre.micro.cache_dinov2 --racine data/etudiants_28 --cache cache
```

**3. Entraîner et calibrer.** Apprend un classifieur par rang, calibre les seuils de décision lot par lot, fixe la
règle macro, et écrit le modèle et sa fiche dans `modeles/`. Moins d'une minute.

```bash
uv run python -m nacre.taxo.pipeline entrainer --train data/etudiants_28 --cache-train cache \
    --macro reports/macro_couleur_angle.csv --sortie modeles/nacre_micro_28.joblib
```

Relancé sur les mêmes données, l'entraînement redonne le même modèle (mêmes coefficients, mêmes seuils).

## Évaluer

Cette commande note la recette rang par rang, en mettant chaque lot de côté à son tour. Elle a besoin du jeu préparé et
des descriptions calculées aux étapes 1 et 2 ci-dessus :

```bash
uv run python scripts/evaluer.py --racine data/etudiants_28 --cache cache
```

Cette commande lance les tests automatiques du code (ils ne demandent ni données ni modèle) :

```bash
uv run pytest -q
```

L'évaluation se fait **par coquillage**, jamais par image, en mettant chaque lot de côté à son tour : un coquillage
n'est jamais lu par un modèle qui a vu son lot.

| Rang | Coquillages notés | Justes | Exactitude équilibrée [intervalle] | Mal lus |
| --- | --- | --- | --- | --- |
| Classe | 28 | 26 | 0,93 [0,83 – 1,00] | 10_1, 11_4 |
| Ordre | 20 | 16 | 0,81 [0,63 – 0,96] | 4_3, 4_4, 20_4, 20_3 |
| Famille | 13 | 11 | 0,86 [0,67 – 1,00] | 4_3, 4_4 |
| Genre | 13 | 13 | 1,00 | aucun |

Ces scores estiment la recette. Le fichier livré, lui, est appris sur les 28 coquillages à la fois : il ne peut pas être
noté sur ces mêmes données.

## Comment le modèle décide

1. **Description.** Chaque image micro est découpée en 16 tuiles de 224 pixels ; DINOv2 (gelé, non réentraîné) résume
   chaque tuile en 768 nombres ; on en fait la moyenne par image.
2. **Classifieur.** Une régression logistique par rang, sur ces descriptions. Les probabilités des images d'un
   coquillage sont moyennées.
3. **Seuil par rang.** Un taxon est retenu si sa probabilité atteint un seuil, calibré sur les coquillages étiquetés
   lus hors de leur lot (prédiction conforme). Garantie de 90 % à la classe, où une erreur fausse toute la suite,
   et de 75 % ensuite. Seuils du modèle livré : classe 0,47 ; ordre 0,36 ; famille 0,44 ; genre 0,69.
4. **Descente.** Un seul taxon retenu : le modèle tranche et passe au rang suivant. Plusieurs : il hésite et s'arrête.
   Aucun : il s'arrête, ou raisonne par élimination parmi les taxons connus (mode « monde clos »).
5. **Réflectance macro.** Si le coquillage a des images macro, un indice d'iridescence peut écarter un ordre :
   iridescence faible, ce n'est pas un ormeau (Lepetellida) ; iridescence forte, ce n'est pas un ordre peu iridescent.

## Ce que le modèle sait et ne sait pas faire

- **Taxons appris** (au moins 3 coquillages) : 2 classes ; 4 ordres (Lepetellida, Pteriida, Trochida, Veneroida) ;
  3 familles (Haliotidae, Pteriidae, Veneridae) ; 2 genres (Haliotis, Pinctada).
- **Réponses possibles** : jusqu'au genre pour Haliotis et Pinctada ; jusqu'à la famille pour Veneroida ; jusqu'à
  l'ordre pour Trochida. L'espèce est calculée mais non rendue : chaque espèce tient dans un seul lot.
- **Ordres non appris** : Ostreida, Pectinida et Unionoida n'ont qu'un coquillage chacun. Le modèle ne peut pas les
  nommer ; il les lit comme l'ordre appris le plus proche, parfois avec assurance.
- **Veneroida** est appris, mais ses 5 coquillages viennent d'un seul lot : sa reconnaissance hors de ce lot n'a pas
  pu être vérifiée.
- **La garantie de 75 % est indicative** : le palier a été choisi après lecture des résultats sur ces mêmes coquillages.
- **La règle macro** repose sur 4 coquillages de référence d'un seul lot : motivée par la physique, pas validée
  statistiquement.
- **20_3** fait partie de l'apprentissage. Avant d'y entrer, il avait été lu à l'aveugle : la micro seule le donnait
  ormeau, la réflectance macro l'a corrigé en Trochida, ce qui est sa vraie taxonomie.

## Usage de l'IA

Le code et les calculs ont été faits avec un assistant IA, tenu par des règles écrites et un registre de chaque essai.
Le dispositif, ses garde-fous et ce qui relève de nos choix sont décrits dans [`ia/README.md`](ia/README.md).
