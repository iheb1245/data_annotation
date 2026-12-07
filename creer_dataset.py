import copy
import json
import os
import re
import cv2

# =============================================================================
# Script UNIQUE qui remplace generer_csv.py + extraire_frames.py +
# organiser_dataset.py.
#
# Pour chaque vidéo listée dans le JSON exporté de Label Studio, il produit :
#
#   dataset/
#     nom_video/
#       frames/            -> toutes les frames de la vidéo, SANS boîte dessinée
#       nom_video.json     -> la tâche Label Studio de cette vidéo, dans le
#                             MÊME FORMAT que l'export d'origine (mêmes clés :
#                             "data", "annotations", "file_upload", etc.),
#                             mais avec les séquences "videorectangle"
#                             DENSIFIÉES : une entrée par frame réelle de la
#                             vidéo, au lieu des seules keyframes.
#
# Principe de densification : entre deux keyframes consécutives A et B
# d'une même séquence, on ajoute une entrée pour CHAQUE frame réelle
# manquante, avec EXACTEMENT les mêmes coordonnées que A (x, y, width,
# height, enabled, rotation...). La boîte reste figée sur A jusqu'à la
# frame de B (pas d'interpolation).
#
# Pourquoi c'est nécessaire : Label Studio n'enregistre une coordonnée que
# sur les keyframes que l'utilisateur a lui-même posées ; rien n'est écrit
# pour les frames intermédiaires dans son export. Pour avoir une coordonnée
# à CHAQUE frame réelle (demande de l'encadrant), il faut donc les ajouter
# nous-mêmes.
#
# Le fps RÉEL de la vidéo (lu avec OpenCV, pas celui supposé par Label
# Studio) est utilisé pour recalculer le champ "frame" de chaque entrée à
# partir de son "time" (frame = round(time * fps_reel)). C'est indispensable
# car le fps interne de Label Studio (framesCount / duration) peut différer
# du fps réel du fichier vidéo -- dans ce projet, souvent un facteur 2 (30
# supposé contre 15 réel). Le champ "time", lui, reste inchangé : c'est déjà
# la valeur correcte en secondes.
#
# Pas de CSV généré. Pas de rectangle dessiné sur les frames (frames brutes).
# =============================================================================


def normaliser_nom_video(nom_video):
    """Normalise les noms de fichiers pour comparer les exports Label Studio
    avec les fichiers réels sur disque (ID ajouté, underscores/spaces, etc.)."""
    nom_video = os.path.basename(nom_video).strip()
    if re.match(r"^[A-Za-z0-9]{8,}-", nom_video):
        nom_video = nom_video.split("-", 1)[1]
    return nom_video.replace("_", " ").lower()


def resoudre_nom_video(video_url, videos_dir):
    """Retrouve le nom de fichier réel de la vidéo dans le dossier videos/,
    en gérant le préfixe d'ID ajouté par Label Studio (ex: '77b2067a-nom.MP4')."""
    nom_video = os.path.basename(video_url)

    if re.match(r"^[A-Za-z0-9]{8,}-", nom_video):
        nom_video_sans_id = nom_video.split("-", 1)[1]
        chemin_test = os.path.join(videos_dir, nom_video_sans_id)
        if os.path.isfile(chemin_test):
            return nom_video_sans_id

    return nom_video


def trouver_chemin_video(nom_video, videos_dir):
    """Cherche le fichier vidéo dans le dossier videos/ (recherche récursive incluse)."""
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


def extraire_frames_video(chemin_video, dossier_frames, pas_frame=1):
    """Extrait les frames BRUTES de la vidéo (aucune boîte dessinée dessus)
    dans dossier_frames. Nommage séquentiel 000000.jpg, 000001.jpg, ...
    Retourne le nombre de frames extraites."""
    cap = cv2.VideoCapture(chemin_video)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la vidéo :", chemin_video)
        return 0

    frame_number = 0
    frames_extraites = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % pas_frame == 0:
            nom_fichier = f"{frames_extraites:06d}.jpg"
            cv2.imwrite(os.path.join(dossier_frames, nom_fichier), frame)
            frames_extraites += 1

        frame_number += 1

    cap.release()
    return frames_extraites


def densifier_sequence(sequence, fps):
    """Remplit les trous entre keyframes consécutives d'une séquence
    videorectangle : entre keyframe A et keyframe B, ajoute une entrée pour
    chaque frame réelle manquante, en RECOPIANT À L'IDENTIQUE les
    coordonnées (x, y, width, height, enabled, rotation...) de A (maintien
    de la valeur, pas d'interpolation). La boîte change donc uniquement
    quand on atteint la keyframe B.
    Le champ "frame" de chaque entrée (keyframes d'origine incluses) est
    recalculé à partir de "time" avec le fps réel de la vidéo."""
    if not sequence:
        return sequence

    sequence_triee = sorted(sequence, key=lambda kf: float(kf.get("time", 0.0)))

    sequence_dense = []
    for i, kf in enumerate(sequence_triee):
        kf = dict(kf)
        kf["frame"] = int(round(float(kf["time"]) * fps))

        if sequence_dense and sequence_dense[-1]["frame"] == kf["frame"]:
            # Deux keyframes Label Studio tombent sur la même frame réelle
            # (ex: deux ajustements à quelques centièmes de seconde d'écart,
            # arrondis sur le même numéro de frame à ce fps). On garde la
            # plus récente plutôt que de créer un doublon.
            sequence_dense[-1] = kf
        else:
            sequence_dense.append(kf)

        if i == len(sequence_triee) - 1:
            break

        kf_A = sequence_dense[-1]
        frame_A = kf_A["frame"]
        frame_B = int(round(float(sequence_triee[i + 1]["time"]) * fps))

        # Frames manquantes entre A (exclu) et B (exclu) : copie exacte de A.
        for frame_i in range(frame_A + 1, frame_B):
            nouvelle_kf = dict(kf_A)
            nouvelle_kf["frame"] = frame_i
            nouvelle_kf["time"] = frame_i / fps
            sequence_dense.append(nouvelle_kf)

    return sequence_dense


def densifier_task(task, fps):
    """Renvoie une COPIE de la tâche Label Studio avec toutes les séquences
    videorectangle densifiées (voir densifier_sequence). Le reste de la
    tâche (data, file_upload, autres résultats comme l'audio, etc.) n'est
    pas modifié."""
    task_dense = copy.deepcopy(task)

    for annotation in task_dense.get("annotations", []):
        for result in annotation.get("result", []):
            if result.get("type") != "videorectangle":
                continue
            sequence = result.get("value", {}).get("sequence", [])
            result["value"]["sequence"] = densifier_sequence(sequence, fps)

    return task_dense


def traiter_video(task, videos_dir, dataset_dir, pas_frame=1):
    """Traite une seule vidéo : extrait ses frames (sans boîte) dans
    dataset/nom_video/frames/, et écrit dataset/nom_video/nom_video.json
    (tâche Label Studio d'origine, avec séquences densifiées)."""
    video_url = task.get("data", {}).get("video_url")
    if not video_url:
        print("Avertissement : tâche sans vidéo, ignorée.")
        return

    nom_video = resoudre_nom_video(video_url, videos_dir)
    chemin_video = trouver_chemin_video(nom_video, videos_dir)
    if chemin_video is None:
        print("Erreur : vidéo introuvable dans videos/ :", nom_video)
        return

    # Lecture du fps réel de la vidéo (nécessaire pour recalculer "frame"
    # à partir de "time" -- voir densifier_sequence).
    cap = cv2.VideoCapture(chemin_video)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la vidéo :", nom_video)
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if fps <= 0:
        fps = 1.0

    nom_base = os.path.splitext(nom_video)[0]
    dossier_video = os.path.join(dataset_dir, nom_base)
    dossier_frames = os.path.join(dossier_video, "frames")
    os.makedirs(dossier_frames, exist_ok=True)

    frames_extraites = extraire_frames_video(chemin_video, dossier_frames, pas_frame)

    task_dense = densifier_task(task, fps)

    chemin_json = os.path.join(dossier_video, f"{nom_base}.json")
    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump([task_dense], f, ensure_ascii=False, indent=2)

    print("----------------------------------------")
    print("Vidéo traitée :", nom_video)
    print("  - fps réel :", fps)
    print("  - frames extraites :", frames_extraites)
    print("  - dossier frames :", dossier_frames)
    print("  - JSON écrit :", chemin_json)
    print("----------------------------------------")


def main():
    dossier_script = os.path.dirname(os.path.abspath(__file__))
    fichier_json = os.path.join(dossier_script, "export_label_studio.json")
    dossier_videos = os.path.join(dossier_script, "videos")
    dossier_dataset = os.path.join(dossier_script, "dataset")

    PAS_FRAME = 1  # 1 = toutes les frames. Mettre N pour ne garder qu'une frame sur N.

    os.makedirs(dossier_dataset, exist_ok=True)

    if not os.path.isfile(fichier_json):
        print("Erreur : fichier JSON introuvable :", fichier_json)
        return

    with open(fichier_json, "r", encoding="utf-8") as f:
        contenu = json.load(f)

    tasks = contenu if isinstance(contenu, list) else [contenu]

    for task in tasks:
        if task is not None:
            traiter_video(task, dossier_videos, dossier_dataset, pas_frame=PAS_FRAME)

    print("Traitement terminé.")


if __name__ == "__main__":
    main()