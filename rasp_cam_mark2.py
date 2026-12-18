import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2


def analyser_forme_et_remplissage(contour, idx, hierarchy, contours_liste):
    """Identifie la forme, son état ('Creuse'/'Pleine') et son centre géométrique."""
    aire = cv2.contourArea(contour)
    if aire < 300:  # Adapté à la résolution 640x360
        return None

    x, y, w, h = cv2.boundingRect(contour)
    perimetre = cv2.arcLength(contour, True)
    if perimetre == 0:
        return None

    # hiérarchie[0][idx] = [Next, Previous, First_Child, Parent]
    first_child = hierarchy[0][idx][2]
    parent = hierarchy[0][idx][3]

    if parent != -1:
        return None

    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = x + w // 2, y + h // 2

    est_creuse = False
    if first_child != -1:
        enfant_idx = first_child
        while enfant_idx != -1:
            aire_enfant = cv2.contourArea(contours_liste[enfant_idx])
            if aire_enfant > 0.12 * aire:
                est_creuse = True
                break
            enfant_idx = hierarchy[0][enfant_idx][0]

    etat = "Creuse" if est_creuse else "Pleine"

    circularite = 4 * np.pi * aire / (perimetre**2)
    ratio_hw = h / float(w) if w > 0 else 0
    ratio_wh = w / float(h) if h > 0 else 0

    if est_creuse and 0.60 <= ratio_wh <= 1.60 and circularite < 0.80:
        forme = "Anneau"
    elif ratio_hw > 2.2 or ratio_wh > 2.2:
        forme = "Pilier"
    elif 0.80 <= ratio_wh <= 1.25 and circularite >= 0.78:
        forme = "Forme circulaire"
    else:
        forme = "Forme"

    return {
        "contour": contour,
        "aire": aire,
        "forme": forme,
        "etat": etat,
        "bbox": (x, y, w, h),
        "centre": (cx, cy),
    }


def dessiner_viseur_recul(image, centre_img, taille_carre=376):
    """Dessine un carré de référence (376 px) au centre de l'image."""
    cx, cy = centre_img
    demi = taille_carre // 2
    x1, y1 = cx - demi, cy - demi
    x2, y2 = cx + demi, cy + demi
    longueur_coin = 36
    couleur_viseur = (255, 180, 0)

    # Croix centrale
    cv2.line(image, (cx - 10, cy), (cx + 10, cy), (0, 0, 255), 2)
    cv2.line(image, (cx, cy - 10), (cx, cy + 10), (0, 0, 255), 2)

    # Cadre de référence discret + coins HUD
    cv2.rectangle(image, (x1, y1), (x2, y2), (120, 100, 0), 1)
    for px, py, sx, sy in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(image, (px, py), (px + sx * longueur_coin, py), couleur_viseur, 2)
        cv2.line(image, (px, py), (px, py + sy * longueur_coin), couleur_viseur, 2)


def calculer_focale_px(taille_ref_px=376.0, taille_ref_cm=40.0, distance_ref_cm=50.0):
    """Calcule la focale équivalente en pixels à partir d'une cible calibrée."""
    return (taille_ref_px * distance_ref_cm) / taille_ref_cm


def extraire_guidage_ardupilot(
    rang,
    item,
    taille_image,
    centre_viseur,
    luminance_moyenne,
    focale_px,
    taille_ref_cm=40.0,
    zone_morte_px=25,
):
    """Calcule distance, dimensions réelles, position précise et ordre de guidage."""
    w_img, h_img = taille_image
    x, y, w, h = item["bbox"]
    cx, cy = item["centre"]

    # Estimation de distance caméra -> obstacle via la taille apparente dominante
    cote_px = max(float(w), float(h), 1.0)
    distance_cm = (taille_ref_cm * focale_px) / cote_px
    distance_m = distance_cm / 100.0

    # Dimensions réelles estimées à cette distance
    largeur_cm = (w * distance_cm) / focale_px
    hauteur_cm = (h * distance_cm) / focale_px
    aire_cm2 = largeur_cm * hauteur_cm

    # Décalage par rapport au centre du viseur (positif = droite / bas en repère image)
    dx_px = cx - centre_viseur[0]
    dy_px = cy - centre_viseur[1]
    distance_viseur_px = float(np.hypot(dx_px, dy_px))

    dx_norm = dx_px / (w_img / 2.0)
    dy_norm = dy_px / (h_img / 2.0)

    # Position verticale et horizontale précises
    if dy_px < -zone_morte_px:
        pos_v = "haut"
    elif dy_px > zone_morte_px:
        pos_v = "bas"
    else:
        pos_v = "centre_v"

    if dx_px < -zone_morte_px:
        pos_h = "gauche"
    elif dx_px > zone_morte_px:
        pos_h = "droite"
    else:
        pos_h = "centre_h"

    if pos_v == "centre_v" and pos_h == "centre_h":
        position_label = "centre"
        secteur_3x3 = "centre"
    else:
        position_label = f"{pos_v}_{pos_h}"
        secteur_3x3 = f"{pos_v}_{pos_h}"

    # Ordre de navigation indicatif (évitement simple)
    if distance_cm < 60.0 and abs(dx_norm) < 0.35 and abs(dy_norm) < 0.35:
        action = "freiner_ou_monter" if dy_norm >= 0 else "freiner_ou_descendre"
    elif pos_h == "gauche":
        action = "decaler_droite"
    elif pos_h == "droite":
        action = "decaler_gauche"
    elif pos_v == "haut":
        action = "descendre"
    elif pos_v == "bas":
        action = "monter"
    else:
        action = "maintenir_cap"

    return {
        "rang": rang,
        "forme": item["forme"],
        "etat": item["etat"],
        "luminance": round(float(luminance_moyenne), 1),
        "distance_cm": round(float(distance_cm), 1),
        "distance_m": round(float(distance_m), 3),
        "dimensions_px": {"largeur": int(w), "hauteur": int(h)},
        "dimensions_cm": {
            "largeur": round(float(largeur_cm), 1),
            "hauteur": round(float(hauteur_cm), 1),
            "aire_cm2": round(float(aire_cm2), 1),
        },
        "centre_px": {"x": int(cx), "y": int(cy)},
        "offset_viseur_px": {
            "dx": int(dx_px),
            "dy": int(dy_px),
            "norme": round(distance_viseur_px, 1),
        },
        "offset_normalise": {
            "dx": round(float(dx_norm), 3),
            "dy": round(float(dy_norm), 3),
        },
        "position": {
            "verticale": pos_v,
            "horizontale": pos_h,
            "label": position_label,
            "secteur_3x3": secteur_3x3,
        },
        "commande_suggeree": action,
    }


def enregistrer_telemetrie_ardupilot(payload, dossier_sortie="ardupilot_telemetry", log_csv=True):
    """Écrit l'état courant dans latest.json (+ historique CSV optionnel)."""
    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)

    latest_path = dossier / "latest.json"
    tmp_path = dossier / "latest.tmp.json"
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_path.replace(latest_path)  # Écriture atomique pour éviter les lectures partielles

    if log_csv:
        csv_path = dossier / "obstacles_log.csv"
        nouveau = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if nouveau:
                writer.writerow(
                    [
                        "timestamp",
                        "rang",
                        "forme",
                        "etat",
                        "distance_m",
                        "largeur_cm",
                        "hauteur_cm",
                        "position",
                        "dx_norm",
                        "dy_norm",
                        "commande_suggeree",
                    ]
                )
            for obs in payload["obstacles"]:
                writer.writerow(
                    [
                        payload["timestamp"],
                        obs["rang"],
                        obs["forme"],
                        obs["etat"],
                        obs["distance_m"],
                        obs["dimensions_cm"]["largeur"],
                        obs["dimensions_cm"]["hauteur"],
                        obs["position"]["label"],
                        obs["offset_normalise"]["dx"],
                        obs["offset_normalise"]["dy"],
                        obs["commande_suggeree"],
                    ]
                )


def traiter_frame_ardupilot(
    frame,
    mode_luminosite="sombre",
    taille_carre_px=376,
    taille_reelle_cm=40.0,
    distance_ref_cm=50.0,
    nb_max_formes=2,
):
    """Pipeline complet réutilisable pour retourner les variables ArduPilot + images."""
    h_img, w_img = frame.shape[:2]
    centre_viseur = (w_img // 2, h_img // 2)
    focale_px = calculer_focale_px(taille_carre_px, taille_reelle_cm, distance_ref_cm)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    thresh_type = cv2.THRESH_BINARY_INV if mode_luminosite == "sombre" else cv2.THRESH_BINARY
    masque = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, blockSize=35, C=10
    )

    kernel = np.ones((5, 5), np.uint8)
    masque_nettoye = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, hierarchy = cv2.findContours(
        masque_nettoye, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    resultat = frame.copy()
    filtre_formes_nb = np.zeros_like(gray)

    dessiner_viseur_recul(resultat, centre_viseur, taille_carre_px)
    cv2.rectangle(
        filtre_formes_nb,
        (centre_viseur[0] - taille_carre_px // 2, centre_viseur[1] - taille_carre_px // 2),
        (centre_viseur[0] + taille_carre_px // 2, centre_viseur[1] + taille_carre_px // 2),
        128,
        1,
    )

    formes_valides = []
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            infos = analyser_forme_et_remplissage(cnt, idx, hierarchy, contours)
            if infos is not None:
                formes_valides.append(infos)

    formes_valides.sort(key=lambda item: item["aire"], reverse=True)
    top_formes = formes_valides[:nb_max_formes]

    obstacles_data = []
    for rang, item in enumerate(top_formes, start=1):
        cnt = item["contour"]
        x, y, w, h = item["bbox"]
        cx, cy = item["centre"]
        lum_moyenne = cv2.mean(gray[y : y + h, x : x + w])[0]

        obs = extraire_guidage_ardupilot(
            rang=rang,
            item=item,
            taille_image=(w_img, h_img),
            centre_viseur=centre_viseur,
            luminance_moyenne=lum_moyenne,
            focale_px=focale_px,
            taille_ref_cm=taille_reelle_cm,
        )
        obstacles_data.append(obs)

        couleur = (0, 255, 0) if item["etat"] == "Pleine" else (0, 255, 255)
        cv2.drawContours(
            filtre_formes_nb,
            [cnt],
            -1,
            255,
            thickness=cv2.FILLED if item["etat"] == "Pleine" else 2,
        )
        cv2.circle(resultat, (cx, cy), 5, (0, 0, 255), -1)
        cv2.arrowedLine(resultat, (cx, cy), centre_viseur, (255, 0, 255), 2, tipLength=0.05)
        cv2.rectangle(resultat, (x, y), (x + w, y + h), couleur, 2)

        texte_haut = (
            f"#{rang} {item['forme']} [{item['etat']}] | "
            f"{obs['dimensions_cm']['largeur']}x{obs['dimensions_cm']['hauteur']}cm"
        )
        texte_dist = (
            f"D:{obs['distance_m']}m | {obs['position']['label']} | {obs['commande_suggeree']}"
        )
        cv2.putText(resultat, texte_haut, (x, max(y - 24, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur, 1)
        cv2.putText(resultat, texte_dist, (x, max(y - 8, 32)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1)

    payload = {
        "timestamp": time.time(),
        "resolution": {"largeur": w_img, "hauteur": h_img},
        "calibration": {
            "taille_carre_px": taille_carre_px,
            "taille_reelle_cm": taille_reelle_cm,
            "distance_ref_cm": distance_ref_cm,
            "focale_px": round(focale_px, 2),
        },
        "obstacle_prioritaire": obstacles_data[0] if obstacles_data else None,
        "obstacles": obstacles_data,
    }
    return payload, resultat, filtre_formes_nb


def initialiser_camera_pi5(largeur=640, hauteur=360):
    """Initialise Picamera2 en 640x360 pour le Camera Module 3 sur Raspberry Pi 5."""
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (largeur, hauteur), "format": "BGR888"}
    )
    picam2.configure(config)

    try:
        picam2.set_controls({"AfMode": 2})
    except Exception as e:
        print(f"Avertissement autofocus : {e}")

    picam2.start()
    time.sleep(1.0)
    return picam2


def main():
    try:
        picam2 = initialiser_camera_pi5(largeur=640, hauteur=360)
    except Exception as e:
        print(f"Impossible d'ouvrir le Camera Module 3 sur Raspberry Pi 5 : {e}")
        return

    MODE_LUMINOSITE = "sombre"
    TAILLE_CARRE_PX = 376
    TAILLE_REELLE_CM = 40.0
    DISTANCE_REF_CM = 50.0
    NB_MAX_FORMES = 2
    DOSSIER_TELEMETRIE = "ardupilot_telemetry"

    try:
        while True:
            frame = picam2.capture_array()
            if frame is None:
                break

            payload, resultat, filtre_formes_nb = traiter_frame_ardupilot(
                frame=frame,
                mode_luminosite=MODE_LUMINOSITE,
                taille_carre_px=TAILLE_CARRE_PX,
                taille_reelle_cm=TAILLE_REELLE_CM,
                distance_ref_cm=DISTANCE_REF_CM,
                nb_max_formes=NB_MAX_FORMES,
            )

            enregistrer_telemetrie_ardupilot(payload, dossier_sortie=DOSSIER_TELEMETRIE, log_csv=True)

            cv2.imshow("Detection & Guidage", resultat)
            cv2.imshow("Filtre Formes Noir et Blanc", filtre_formes_nb)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
