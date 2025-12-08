# Chemins
VIDEO_PATH = "./data/input1.mp4"

# Paramètres MediaPipe
MODEL_COMPLEXITY = 2

# Paramètres de l'Analyse Automatique
START_THRESHOLD = 0.018     # Vitesse min pour déclencher l'enregistrement
STOP_PATIENCE_SECONDS = 2.0 # Arrêt après X secondes d'immobilité
MISSING_PATIENCE_SECONDS = 0.5 # Arrêt après X secondes de perte de tracking

# Paramètres de Traitement du Signal
SMOOTHING_WINDOW = 5        # Fenêtre de lissage (moyenne mobile)
PEAK_DISTANCE = 10          # Distance min entre deux pics
PEAK_HEIGHT = 0.02          # Hauteur min d'un pic