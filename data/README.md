# Données

Déposer ici les jeux fournis par les organisateurs. Les images ne sont jamais versionnées : git ignore tout le contenu
de ce dossier, sauf ce fichier.

## Disposition attendue

```
data/
├── dataset_etudiants/              jeu étiqueté : sert à entraîner et à évaluer
│   ├── dataset_nacre_train.csv
│   ├── dictionnaire.csv
│   ├── micro/lot03_ind1/*.tif      un dossier par coquillage : lot<LL>_ind<I>
│   └── macro/lot20_ind3/*.tif
├── dataset_jury/                   jeu à identifier
│   ├── dataset_nacre_test.csv
│   ├── dictionnaire.csv
│   ├── micro/lot06_ind1/*.tif
│   └── macro/lot20_ind6/*.tif
└── etudiants_28/                   créé par scripts/preparer_donnees.py (voir le README principal)
```

Un coquillage est identifié par le couple (lot, individu). Le dossier `macro/` est facultatif.

## Tableau des images

Un fichier `.csv` par jeu, une ligne par image.

| Colonne | Contenu | Exemple |
| --- | --- | --- |
| `classe`, `ordre`, `famille`, `genre`, `espece` | taxonomie, seulement dans le jeu étiqueté ; `Inconnu` si le rang n'est pas renseigné | `Gasteropode`, `Lepetellida`, `Haliotidae`, `Haliotis`, `Inconnu` |
| `lot`, `individu`, `piece` | identité du coquillage et du fragment | `3`, `1`, `a` |
| `dossier` | `micro` ou `macro` | `micro` |
| `sous_dossier` | dossier du coquillage | `lot03_ind1` |
| `nom_image` | nom du fichier | `P2g_3-1a_1_200x200.tif` |
| `grossissement` | micro seulement | `200x200`, `200x500`, `200x1500` |
| `vitesse_obturation_(s)`, `angle_illumination`, `ouverture` | macro seulement | |

Un jeu à identifier sans tableau est accepté par l'interface : chaque sous-dossier de `micro/` est alors lu comme un
coquillage.

## Coquillage 20_3 : à vérifier

Le coquillage 20_3 (Trochida, *Monodonta*) est étiqueté et le modèle livré a appris dessus. Avant toute prédiction ou
tout réentraînement, vérifier que :

- ses images sont dans le jeu d'entraînement : `dataset_etudiants/micro/lot20_ind3/` (15 images) et
  `dataset_etudiants/macro/lot20_ind3/` ;
- il n'est pas dans le jeu du jury : pas de dossier `dataset_jury/micro/lot20_ind3/`, et aucune ligne du lot 20,
  individu 3 dans `dataset_jury/dataset_nacre_test.csv`.

Le jeu du jury compte alors 4 coquillages : 6_1, 14_1, 16_1 et 20_6. S'il contenait 20_3, celui-ci serait « reconnu »
plutôt que prédit.

Ses images micro ne figurent pas dans `dataset_nacre_train.csv` : `scripts/preparer_donnees.py` ajoute leurs lignes au
tableau (voir le README principal).
