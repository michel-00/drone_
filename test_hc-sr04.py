from time import sleep
from gpiozero import DistanceSensor

# TRIG -> GPIO 23 (Pin 16)
# ECHO -> GPIO 24 (Pin 18) via le pont diviseur 5V -> 3,3V
sensor = DistanceSensor(echo=24, trigger=23, max_distance=4.0)

print("Démarrage du test HC-SR04... Appuyez sur Ctrl+C pour arrêter.")

try:
    while True:
        distance_cm = sensor.distance * 100
        print(f"Distance mesurée : {distance_cm:.1f} cm")
        sleep(0.3)
except KeyboardInterrupt:
    print("\nTest arrêté proprement.")
finally:
    sensor.close()
