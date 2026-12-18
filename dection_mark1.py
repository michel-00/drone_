import threading
import time
from collections import deque
from statistics import median

import cv2
import numpy as np
from gpiozero import DistanceSensor
from picamera2 import Picamera2

# --- Paramètres matériels HC-SR04 (Raspberry Pi 5) ---
TRIG_PIN = 23
ECHO_PIN = 24
MAX_DISTANCE_M = 4.0

# --- Paramètres de calibration caméra (1280x720) ---
# À ajuster avec un objet de largeur connue à une distance mesurée :
# FOCALE_PX = (largeur_px * distance_cm) / largeur_reelle_cm
FOCALE_PX = 1000.0
MIN_DISTANCE_CM = 2.0
MAX_DISTANCE_CM = 400.0


class UltrasonicReader:
    """Lecture non bloquante du HC-SR04 avec filtre médian."""

    def __init__(self, echo_pin=ECHO_PIN, trigger_pin=TRIG_PIN, max_distance_m=MAX_DISTANCE_M):
        self.sensor = DistanceSensor(
            echo=echo_pin,
            trigger=trigger_pin,
            max_distance=max_distance_m,
        )
        self._samples = deque(maxlen=5)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                dist_cm = self.sensor.distance * 100.0
                if MIN_DISTANCE_CM <= dist_cm <= MAX_DISTANCE_CM:
                    with self._lock:
                        self._samples.append(dist_cm)
            except Exception:
                pass
            time.sleep(0.08)

    def get_distance_cm(self):
        with self._lock:
            if not self._samples:
                return None
            return float(median(self._samples))

    def close(self):
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        self.sensor.close()


def analyser_forme_et_remplissage(contour, idx, hierarchy, contours_liste):
    """Identifie la forme, son état ('Creuse'/'Pleine') et son centre géométrique."""
    aire = cv2.contourArea(contour)
    if aire < 800:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    perimetre = cv2.arcLength(contour, True)
    if perimetre == 0:
        return None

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


def dessiner_viseur_recul(image, centre_img, taille_carre=140):
    """Dessine un carré de visée façon caméra de recul au centre de l'image."""
    cx, cy = centre_img
    demi = taille_carre // 2
    x1, y1 = cx - demi, cy - demi
    x2, y2 = cx + demi, cy + demi
    longueur_coin = 25
    couleur_viseur = (255, 180, 0)

    cv2.line(image, (cx - 10, cy), (cx + 10, cy), (0, 0, 255), 2)
    cv2.line(image, (cx, cy - 10), (cx, cy + 10), (0, 0, 255), 2)

    for px, py, dx, dy in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(image, (px, py), (px + dx * longueur_coin, py), couleur_viseur, 2)
        cv2.line(image, (px, py), (px, py + dy * longueur_coin), couleur_viseur, 2)


def initialiser_camera_pi5(largeur=1280, hauteur=720):
    """Initialise Picamera2 pour le Camera Module 3 sur Raspberry Pi 5."""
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


def estimer_dimensions_cm(w_px, h_px, distance_cm, focale_px=FOCALE_PX):
    """Estime largeur et hauteur réelles (en cm) à partir de la distance HC-SR04."""
    if distance_cm is None or distance_cm <= 0 or focale_px <= 0:
        return None, None
    largeur_cm = (w_px * distance_cm) / focale_px
    hauteur_cm = (h_px * distance_cm) / focale_px
    return largeur_cm, hauteur_cm


def main():
    ultrason = UltrasonicReader()
    ultrason.start()

    try:
        picam2 = initialiser_camera_pi5(largeur=1280, hauteur=720)
    except Exception as e:
        print(f"Impossible d'ouvrir le Camera Module 3 sur Raspberry Pi 5 : {e}")
        ultrason.close()
        return

    MODE_LUMINOSITE = "sombre"
    TAILLE_CARRE_PX = 140
    NB_MAX_FORMES = 2
    dernier_log = 0.0

    try:
        while True:
            frame = picam2.capture_array()
            if frame is None:
                break

            dist_cm = ultrason.get_distance_cm()
            h_img, w_img = frame.shape[:2]
            centre_viseur = (w_img // 2, h_img // 2)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (7, 7), 0)

            thresh_type = (
                cv2.THRESH_BINARY_INV if MODE_LUMINOSITE == "sombre" else cv2.THRESH_BINARY
            )
            masque = cv2.adaptiveThreshold(
                blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_type,
                blockSize=35,
                C=10,
            )

            kernel = np.ones((5, 5), np.uint8)
            masque_nettoye = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel, iterations=2)

            contours, hierarchy = cv2.findContours(
                masque_nettoye, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )

            resultat = frame.copy()
            filtre_formes_nb = np.zeros_like(gray)

            dessiner_viseur_recul(resultat, centre_viseur, TAILLE_CARRE_PX)
            cv2.rectangle(
                filtre_formes_nb,
                (centre_viseur[0] - TAILLE_CARRE_PX // 2, centre_viseur[1] - TAILLE_CARRE_PX // 2),
                (centre_viseur[0] + TAILLE_CARRE_PX // 2, centre_viseur[1] + TAILLE_CARRE_PX // 2),
                128,
                1,
            )

            # Bandeau de distance HC-SR04 en haut à gauche
            dist_txt = f"HC-SR04: {dist_cm:.1f} cm" if dist_cm is not None else "HC-SR04: N/A"
            cv2.putText(
                resultat, dist_txt, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2
            )

            formes_valides = []
            if hierarchy is not None:
                for idx, cnt in enumerate(contours):
                    infos = analyser_forme_et_remplissage(cnt, idx, hierarchy, contours)
                    if infos is not None:
                        formes_valides.append(infos)

            formes_valides.sort(key=lambda item: item["aire"], reverse=True)
            top_formes = formes_valides[:NB_MAX_FORMES]

            logs_obstacles = []
            for rang, item in enumerate(top_formes, start=1):
                cnt = item["contour"]
                forme = item["forme"]
                etat = item["etat"]
                x, y, w, h = item["bbox"]
                cx, cy = item["centre"]
                centre_forme = (cx, cy)

                largeur_cm, hauteur_cm = estimer_dimensions_cm(w, h, dist_cm)

                if etat == "Pleine":
                    cv2.drawContours(filtre_formes_nb, [cnt], -1, 255, thickness=cv2.FILLED)
                    couleur = (0, 255, 0)
                else:
                    cv2.drawContours(filtre_formes_nb, [cnt], -1, 255, thickness=2)
                    couleur = (0, 255, 255)

                cv2.circle(resultat, centre_forme, 5, (0, 0, 255), -1)
                cv2.arrowedLine(
                    resultat, centre_forme, centre_viseur, (255, 0, 255), 2, tipLength=0.05
                )
                cv2.rectangle(resultat, (x, y), (x + w, y + h), couleur, 2)

                if largeur_cm is not None and hauteur_cm is not None:
                    texte_dim = f"Dim: {largeur_cm:.1f}x{hauteur_cm:.1f}cm ({w}x{h}px)"
                    logs_obstacles.append(
                        f"#{rang} {forme}[{etat}] {largeur_cm:.1f}x{hauteur_cm:.1f}cm"
                    )
                else:
                    texte_dim = f"Dim: {w}x{h}px (dist indisponible)"
                    logs_obstacles.append(f"#{rang} {forme}[{etat}] {w}x{h}px")

                cv2.putText(
                    resultat,
                    f"#{rang} {forme} [{etat}]",
                    (x, max(y - 25, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    couleur,
                    2,
                )
                cv2.putText(
                    resultat,
                    texte_dim,
                    (x, max(y - 7, 38)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    2,
                )

            now = time.monotonic()
            if now - dernier_log >= 0.4:
                dernier_log = now
                if logs_obstacles:
                    print(f"{dist_txt} | " + " | ".join(logs_obstacles))
                else:
                    print(f"{dist_txt} | Aucun obstacle")

            cv2.imshow("Detection & Guidage", resultat)
            cv2.imshow("Filtre Formes Noir et Blanc", filtre_formes_nb)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        picam2.stop()
        ultrason.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
