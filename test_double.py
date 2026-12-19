from time import sleep
from gpiozero import DistanceSensor

MODE_TEST = "both"  # "both", "obstacle", "altitude"
HAUTEUR_SOL_REF_CM = None

capteur_obstacle = None
capteur_altitude = None

if MODE_TEST in ("both", "obstacle"):
    capteur_obstacle = DistanceSensor(echo=24, trigger=23, max_distance=4.0)

if MODE_TEST in ("both", "altitude"):
    capteur_altitude = DistanceSensor(echo=27, trigger=17, max_distance=4.0)

print(f"Test HC-SR04 (mode={MODE_TEST})... Ctrl+C pour arrêter.")

try:
    while True:
        parties = []
        if capteur_obstacle is not None:
            dist_obs_cm = capteur_obstacle.distance * 100
            parties.append(f"Obstacle : {dist_obs_cm:5.1f} cm")

        if capteur_altitude is not None:
            dist_alt_cm = capteur_altitude.distance * 100
            alt_cm = (
                dist_alt_cm
                if HAUTEUR_SOL_REF_CM is None
                else HAUTEUR_SOL_REF_CM - dist_alt_cm
            )
            parties.append(f"Alt. brute : {dist_alt_cm:5.1f} cm | Altitude : {alt_cm:5.1f} cm")

        print(" | ".join(parties))
        sleep(0.3)
except KeyboardInterrupt:
    print("\nTest arrêté proprement.")
finally:
    if capteur_obstacle is not None:
        capteur_obstacle.close()
    if capteur_altitude is not None:
        capteur_altitude.close()
