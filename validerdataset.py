import json
import os
import re
import cv2

# =============================================================================
# Script de VALIDATION VISUELLE, à exécuter APRÈS creer_dataset.py.
#
# Contrairement à la version précédente, il ne recalcule PLUS sa propre
# interpolation : il lit directement dataset/nom_video/nom_video.json, le
# JSON déjà densifié par creer_dataset.py (une entrée par frame réelle,
# coordonnées interpolées linéairement entre keyframes -- voir
# densifier_sequence dans creer_dataset.py). Il dessine EXACTEMENT ces
# coordonnées, frame par frame, sans aucune logique de dessin propre à ce
# script. Ce qu'on voit dans verif/ est donc rigoureusement ce qui sera
# utilisé pour l'entraînement, pas une approximation recalculée à part.
#
# Résultat, pour chaque vidéo :
#   dataset/nom_video/verif/000000.jpg, 000001.jpg, ...
#
# La numérotation des fichiers correspond exactement à celle produite par
# extraire_frames_video() dans creer_dataset.py (mêmes noms, même ordre),
# ce qui permet de comparer frames/000123.jpg et verif/000123.jpg côte à
# côte pour vérifier que la boîte est bien alignée sur le drone.
# =============================================================================


def normaliser_nom_video(nom_video):
    """Normalise les noms de fichiers pour comparer les exports Label Studio
    avec les fichiers réels sur disque (ID ajouté, underscores/spaces, etc.)."""
    nom_video = os.path.basename(nom_video).strip()
    if re.match(r"^[A-Za-z0-9]{8,}-", nom_video):
        nom_video = nom_video.split("-", 1)[1]
    return nom_video.replace("_", " ").lower()


def resoudre_nom_video(video_url, videos_dir):
    """Identique à creer_dataset.py : retrouve le nom réel du fichier vidéo
    en retirant le préfixe d'ID ajouté par Label Studio si besoin."""
    nom_video = os.path.basename(video_url)

    if re.match(r"^[A-Za-z0-9]{8,}-", nom_video):
        nom_video_sans_id = nom_video.split("-", 1)[1]
        chemin_test = os.path.join(videos_dir, nom_video_sans_id)
        if os.path.isfile(chemin_test):
            return nom_video_sans_id

    return nom_video


def trouver_chemin_video(nom_video, videos_dir):
    """Identique à creer_dataset.py : recherche récursive du fichier vidéo."""
    chemin_video = os.path.join(videos_dir, nom_video)
    if os.path.isfile(chemin_video):
        return chemin_video

    nom_cible_normalise = normaliser_nom_video(nom_video)
    for root, _, fichiers in os.walk(videos_dir):
        for fichier in fichiers:
            if fichier == nom_video:
                return os.path.join(root, fichier)
            if normaliser_nom_video(fichier) == nom_cible_normalise:
                return os.path.join(root, fichier)

    return None


def boites_par_frame(task):
    """Construit, à partir de la tâche DENSIFIÉE (une entrée par frame réelle
    dans "sequence"), un dict {index_frame_0_based: (x, y, width, height)}
    ne gardant que les pistes "Drone" et les entrées "enabled": true.

    Conversion d'index : Label Studio numérote ses frames à partir de 1
    (voir "frame": 1 pour time=0 dans l'export), alors que
    extraire_frames_video() de creer_dataset.py nomme sa toute première
    frame extraite 000000.jpg. On soustrait donc 1 au champ "frame" du JSON
    pour retomber sur l'index de fichier 0-based utilisé dans frames/."""
    boites = {}
    for annotation in task.get("annotations", []):
        for result in annotation.get("result", []):
            value = result.get("value", {})
            if result.get("type") != "videorectangle" or "Drone" not in value.get("labels", []):
                continue
            for point in value.get("sequence", []):
                if not point.get("enabled", False):
                    continue
                index_fichier = int(point["frame"]) - 1
                boites[index_fichier] = (
                    float(point["x"]),
                    float(point["y"]),
                    float(point["width"]),
                    float(point["height"]),
                )
    return boites


def dessiner_boite(frame, boite):
    """Dessine sur frame (modifiée en place) la boîte EXACTE (x, y, width,
    height, en % de l'image) fournie -- aucune interpolation ni "hold" ici,
    ce sont les coordonnées telles qu'elles se trouvent dans le JSON
    densifié."""
    hauteur, largeur = frame.shape[:2]
    x, y, w, h = boite
    x1, y1 = round(x * largeur / 100), round(y * hauteur / 100)
    x2, y2 = round((x + w) * largeur / 100), round((y + h) * hauteur / 100)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "drone", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)


def generer_verif_video(nom_base, dossier_video, videos_dir, pas_frame=1):
    """Pour un dossier dataset/nom_video/ déjà produit par creer_dataset.py :
    lit nom_video.json (densifié), retrouve la vidéo source, et écrit dans
    dataset/nom_video/verif/ une frame par frame réelle avec la boîte
    EXACTE du JSON dessinée dessus (pas de recalcul)."""
    chemin_json = os.path.join(dossier_video, f"{nom_base}.json")
    if not os.path.isfile(chemin_json):
        print("Avertissement : JSON densifié introuvable, ignoré :", chemin_json)
        return

    with open(chemin_json, "r", encoding="utf-8") as f:
        contenu = json.load(f)
    task = contenu[0] if isinstance(contenu, list) else contenu

    video_url = task.get("data", {}).get("video_url")
    if not video_url:
        print("Avertissement : JSON sans video_url, ignoré :", chemin_json)
        return

    nom_video = resoudre_nom_video(video_url, videos_dir)
    chemin_video = trouver_chemin_video(nom_video, videos_dir)
    if chemin_video is None:
        print("Erreur : vidéo introuvable dans videos/ :", nom_video)
        return

    boites = boites_par_frame(task)

    cap = cv2.VideoCapture(chemin_video)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la vidéo :", nom_video)
        return

    dossier_verif = os.path.join(dossier_video, "verif")
    os.makedirs(dossier_verif, exist_ok=True)

    frame_number = 0
    frames_ecrites = 0
    frames_avec_boite = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % pas_frame == 0:
            boite = boites.get(frames_ecrites)
            if boite is not None:
                dessiner_boite(frame, boite)
                frames_avec_boite += 1

            nom_fichier = f"{frames_ecrites:06d}.jpg"
            cv2.imwrite(os.path.join(dossier_verif, nom_fichier), frame)
            frames_ecrites += 1

        frame_number += 1

    cap.release()

    print("----------------------------------------")
    print("Vérif générée :", nom_video)
    print("  - frames écrites :", frames_ecrites)
    print("  - frames avec boîte :", frames_avec_boite)
    print("  - dossier :", dossier_verif)
    print("----------------------------------------")


def main():
    dossier_script = os.path.dirname(os.path.abspath(__file__))
    dossier_videos = os.path.join(dossier_script, "videos")
    dossier_dataset = os.path.join(dossier_script, "dataset")

    PAS_FRAME = 1  # doit être le MÊME que dans creer_dataset.py pour que
                   # frames/ et verif/ restent alignées frame à frame.

    if not os.path.isdir(dossier_dataset):
        print("Erreur : dossier dataset introuvable (lance d'abord creer_dataset.py) :", dossier_dataset)
        return

    for nom_base in sorted(os.listdir(dossier_dataset)):
        dossier_video = os.path.join(dossier_dataset, nom_base)
        if not os.path.isdir(dossier_video):
            continue
        generer_verif_video(nom_base, dossier_video, dossier_videos, pas_frame=PAS_FRAME)

    print("Validation terminée.")


if __name__ == "__main__":
    main()