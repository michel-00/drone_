import json
import time
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2

# Calibration de référence : carré de 40 cm à 50 cm => 376 px en 640x360
LARGEUR_IMG = 640
HAUTEUR_IMG = 360
TAILLE_CARRE_REF_PX = 376.0
TAILLE_CARRE_REF_CM = 40.0
DISTANCE_REF_CM = 50.0
FOCALE_PX = (TAILLE_CARRE_REF_PX * DISTANCE_REF_CM) / TAILLE_CARRE_REF_CM  # 470.0 px


def mesurer_obstacle_monoculaire(contour, centre_img, focale_px=FOCALE_PX, taille_connue_cm=None):
    """
    Mesure la géométrie 2D et, si `taille_connue_cm` est fournie, estime Z et dimensions.
    Retourne None si la distance ne peut pas être estimée de façon fiable.
    """
    aire_px = cv2.contourArea(contour)
    if aire_px < 300:
        return None

    # Boîte orientée (plus fidèle qu'un rectangle aligné aux axes sur objets inclinés)
    rect = cv2.minAreaRect(contour)
    (_, _), (w_rot, h_rot), angle_deg = rect
    cote_max_px = max(w_rot, h_rot)
    if cote_max_px <= 1.0:
        return None

    x, y, w_bbox, h_bbox = cv2.boundingRect(contour)
    m = cv2.moments(contour)
    cx = int(m["m10"] / m["m00"]) if m["m00"] != 0 else x + w_bbox // 2
    cy = int(m["m01"] / m["m00"]) if m["m00"] != 0 else y + h_bbox // 2

    dx_px = cx - centre_img[0]
    dy_px = cy - centre_img[1]

    # Angles approximatifs par rapport à l'axe optique (en degrés)
    angle_h_deg = float(np.degrees(np.arctan2(dx_px, focale_px)))
    angle_v_deg = float(np.degrees(np.arctan2(dy_px, focale_px)))

    distance_cm = None
    dimensions_cm = None
    if taille_connue_cm is not None and taille_connue_cm > 0:
        distance_cm = (taille_connue_cm * focale_px) / cote_max_px
        dimensions_cm = {
            "largeur_est_cm": round((w_rot * distance_cm) / focale_px, 1),
            "hauteur_est_cm": round((h_rot * distance_cm) / focale_px, 1),
            "angle_rect_deg": round(angle_deg, 1),
        }

    return {
        "centre_px": (cx, cy),
        "offset_px": (dx_px, dy_px),
        "angles_deg": {"horizontal": round(angle_h_deg, 1), "vertical": round(angle_v_deg, 1)},
        "taille_px": {"bbox_w": w_bbox, "bbox_h": h_bbox, "rot_max": round(cote_max_px, 1)},
        "distance_cm": round(distance_cm, 1) if distance_cm is not None else None,
        "dimensions_cm": dimensions_cm,
    }


def verifier_calibration_50cm(frame, carre_px=376, taille_cm=40.0, dist_cm=50.0):
    """Affiche l'écart entre la focale théorique et la focale mesurée sur un carré témoin."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    demi = int(carre_px // 2)
    cv2.rectangle(frame, (cx - demi, cy - demi), (cx + demi, cy + demi), (255, 180, 0), 2)
    f_calc = (carre_px * dist_cm) / taille_cm
    cv2.putText(
        frame,
        f"Ref {carre_px}px={taille_cm}cm@{dist_cm}cm | f={f_calc:.1f}px",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 180, 0),
        2,
    )


def sauvegarder_mesures_json(mesures, chemin="ardupilot_telemetry/mesures.json"):
    dossier = Path(chemin).parent
    dossier.mkdir(parents=True, exist_ok=True)
    tmp = Path(chemin).with_suffix(".tmp")
    tmp.write_text(json.dumps(mesures, indent=2), encoding="utf-8")
    tmp.replace(chemin)


def main():
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (LARGEUR_IMG, HAUTEUR_IMG), "format": "BGR888"}
    )
    picam2.configure(config)
    try:
        # Verrouiller le focus (AfMode=0/manuel) ou tester AfMode=2 après calibration
        picam2.set_controls({"AfMode": 2})
    except Exception:
        pass
    picam2.start()
    time.sleep(1.0)

    centre_img = (LARGEUR_IMG // 2, HAUTEUR_IMG // 2)

    try:
        while True:
            frame = picam2.capture_array()
            if frame is None:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            masque = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
            )
            masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

            contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]

            visu = frame.copy()
            verifier_calibration_50cm(visu, TAILLE_CARRE_REF_PX, TAILLE_CARRE_REF_CM, DISTANCE_REF_CM)

            mesures = []
            for idx, cnt in enumerate(contours, start=1):
                # Mets None si la taille réelle de l'obstacle n'est pas connue
                m = mesurer_obstacle_monoculaire(cnt, centre_img, FOCALE_PX, taille_connue_cm=40.0)
                if not m:
                    continue
                mesures.append({"id": idx, **m})

                x, y, w_b, h_b = (
                    m["centre_px"][0] - m["taille_px"]["bbox_w"] // 2,
                    m["centre_px"][1] - m["taille_px"]["bbox_h"] // 2,
                    m["taille_px"]["bbox_w"],
                    m["taille_px"]["bbox_h"],
                )
                cv2.rectangle(visu, (x, y), (x + w_b, y + h_b), (0, 255, 0), 2)
                dist_txt = f"{m['distance_cm']}cm" if m["distance_cm"] is not None else "Z=N/A"
                cv2.putText(
                    visu,
                    f"#{idx} {dist_txt} h={m['angles_deg']['horizontal']} v={m['angles_deg']['vertical']}",
                    (max(x, 5), max(y - 8, 45)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 255, 0),
                    2,
                )

            sauvegarder_mesures_json({"ts": time.time(), "focale_px": FOCALE_PX, "objets": mesures})
            cv2.imshow("Calibration & Mesures", visu)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
