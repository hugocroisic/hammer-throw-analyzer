# src/config.py

# --- PARAMÈTRES VIDÉO ---
VIDEO_PATH = "./data/input3.mp4"
MODEL_COMPLEXITY = 2 

# --- RÉGLAGES FINS DE L'ANALYSE ---

# 1. Lissage (Moyenne mobile)
# Augmentez ceci pour "calmer" la courbe. 
# Valeur précédente : 5. Nouvelle valeur : 7 ou 9.
SMOOTHING_WINDOW = 9

# 2. Distance minimale entre deux pics (en frames)
# Vos tours rapides durent environ 0.52s. À 25 FPS, ça fait 13 frames.
# Si on met 12, on empêche le logiciel de voir deux pics trop collés.
PEAK_DISTANCE = 12 

# 3. Vitesse minimale pour être considéré comme un "Tour" (en m/s)
# Si vous avez calibré à 1m70, vos vitesses réelles sont > 2.5 m/s.
# On met 2.2 pour être sûr d'ignorer les mouvements parasites de préparation.
PEAK_HEIGHT = 2.5

# --- SEUILS AUTOMATIQUES (START/STOP) ---
START_THRESHOLD = 0.02
STOP_PATIENCE_SECONDS = 0.8 # On arrête un peu plus vite si ça ne bouge plus
MISSING_PATIENCE_SECONDS = 0.5