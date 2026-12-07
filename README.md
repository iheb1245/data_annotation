# Projet d'annotation de videos de drones

Ce projet transforme les annotations video exportees depuis **Label Studio** en un jeu de donnees local exploitable pour l'entrainement.

Il extrait toutes les frames des videos, densifie les annotations `videorectangle` afin d'obtenir une position par frame, puis genere des images de verification sur lesquelles les boites sont dessinees.

## Contenu du projet

```text
data_annotation/
|-- creer_dataset.py
|-- validerdataset.py
|-- export_label_studio.json
|-- README.md
|-- videos/
|   `-- 2026_10_08_15_59_47.mp4
`-- dataset/
    `-- 2026_10_08_15_59_47/
        |-- frames/
        |   |-- 000000.jpg
        |   `-- ...
        |-- verif/
        |   |-- 000000.jpg
        |   `-- ...
        `-- 2026_10_08_15_59_47.json
```

> Le dossier `dataset/` est genere par les scripts. Il n'est pas necessaire de le creer manuellement.

## Fichiers

### `creer_dataset.py`

Ce script realise la preparation du dataset :

1. Lit `export_label_studio.json`.
2. Retrouve chaque video dans le dossier `videos/`.
3. Lit son FPS reel avec OpenCV.
4. Extrait ses frames dans `dataset/<nom_video>/frames/`.
5. Densifie les annotations video.
6. Ecrit une copie de la tache Label Studio dans `dataset/<nom_video>/<nom_video>.json`.

Le fichier JSON conserve la structure de l'export Label Studio. Les sequences `videorectangle` sont completees afin d'avoir une entree pour chaque frame.

Pour recalculer les numeros de frame, le script utilise :

```text
frame = round(time * fps_reel)
```

Le champ `time` est conserve. Entre deux keyframes, les coordonnees de la keyframe precedente sont recopiees jusqu'a la keyframe suivante : aucune interpolation geometrique n'est appliquee.

### `validerdataset.py`

Ce script genere, apres la creation du dataset, les images de verification :

1. Lit les fichiers JSON densifies du dossier `dataset/`.
2. Selectionne les boites dont l'etiquette est `Drone`.
3. Ignore les entrees `enabled: false`.
4. Dessine chaque boite sur les frames correspondantes.
5. Enregistre les resultats dans `dataset/<nom_video>/verif/`.

Les fichiers `frames/` et `verif/` utilisent les memes noms, ce qui permet de comparer facilement une frame brute avec sa version annotee.

## Format des donnees

Les coordonnees du format Label Studio sont proportionnelles :

- `x` : position horizontale en pourcentage de la largeur
- `y` : position verticale en pourcentage de la hauteur
- `width` : largeur en pourcentage de l'image
- `height` : hauteur en pourcentage de l'image
- `frame` : numero de frame Label Studio
- `time` : temps en secondes
- `enabled` : indique si la boite est active

Les boites sont converties en pixels uniquement lors de la generation des images de verification.

## Prerequis

- Python 3
- OpenCV pour Python

Installation de la dependance :

```powershell
py -m pip install opencv-python
```

## Utilisation

### 1. Placer les donnees

Placez les videos dans `videos/` et l'export JSON dans la racine du projet sous le nom :

```text
export_label_studio.json
```

### 2. Generer le dataset

Depuis la racine du projet :

```powershell
py creer_dataset.py
```

Le script produit un sous-dossier dans `dataset/` pour chaque video trouvee.

### 3. Generer les images de verification

```powershell
py validerdataset.py
```

Comparez les images des dossiers `frames/` et `verif/` pour verifier que les boites suivent correctement les drones.

## Configuration

Dans chaque script, la constante suivante definit le taux d'extraction :

```python
PAS_FRAME = 1
```

- `1` conserve toutes les frames.
- `N` conserve une frame sur `N`.

Les deux scripts doivent obligatoirement utiliser la meme valeur de `PAS_FRAME` afin que les dossiers `frames/` et `verif/` restent alignes.

## Recherche et resolution des fichiers

Les scripts prennent en charge les noms de fichiers auxquels Label Studio ajoute un identifiant, par exemple :

```text
78/901c8d1f-2026_10_08_15_59_47.mp4
```

Ils retirent l'identifiant du nom, normalisent les espaces et les underscores, puis cherchent la video correspondante sous `videos/`, y compris dans les sous-dossiers.
