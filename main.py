# main.py
import cv2
import src.config as cfg
from src.detector import PoseDetector
from src.processor import calculate_distance, smooth_data, analyze_phases
from src.visualizer import show_final_graph

def main():
    # 1. Initialisation
    video = cv2.VideoCapture(cfg.VIDEO_PATH)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    print(f"FPS détecté : {fps}")
    
    detector = PoseDetector(complexity=cfg.MODEL_COMPLEXITY)

    # Variables d'état
    raw_speeds = []
    frame_indices = []
    prev_pos = None
    frame_idx = 0
    
    is_started = False
    inactivity_counter = 0
    missing_counter = 0
    
    # Seuils convertis en frames
    patience_static_frames = int(fps * cfg.STOP_PATIENCE_SECONDS)
    patience_missing_frames = int(fps * cfg.MISSING_PATIENCE_SECONDS)

    print("--- Démarrage de l'analyse ---")

    while True:
        ret, frame = video.read()
        if not ret: break
        
        frame_idx += 1
        
        # 2. Détection
        results, image_rgb = detector.process_frame(frame)
        current_pos = detector.get_hand_center(results)
        
        # 3. Calcul de vitesse instantanée
        speed = 0
        has_detection = False
        
        if current_pos:
            has_detection = True
            missing_counter = 0
            detector.draw_landmarks(image_rgb, results) # Optionnel
            
            speed = calculate_distance(current_pos, prev_pos)
            prev_pos = current_pos
        else:
            missing_counter += 1

        # 4. Logique Automatique (Start / Stop)
        if not is_started:
            if speed > cfg.START_THRESHOLD:
                print(f"Action détectée (Frame {frame_idx})")
                is_started = True
                raw_speeds = [] # Reset
                frame_indices = []
        
        if is_started:
            raw_speeds.append(speed)
            frame_indices.append(frame_idx)
            
            # Conditions d'arrêt
            if speed < 0.005: inactivity_counter += 1
            else: inactivity_counter = 0
            
            if missing_counter > patience_missing_frames:
                print("Arrêt : Perte de tracking.")
                break
            if inactivity_counter > patience_static_frames:
                print("Arrêt : Athlète immobile.")
                break

        # Affichage vidéo
        cv2.imshow("Analyseur", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    video.release()
    cv2.destroyAllWindows()

    # 5. Post-traitement et Affichage
    if len(raw_speeds) > 20:
        smoothed = smooth_data(raw_speeds, cfg.SMOOTHING_WINDOW)
        # Ajustement des indices pour le lissage
        smoothed_indices = frame_indices[cfg.SMOOTHING_WINDOW-1:]
        
        analysis = analyze_phases(smoothed, smoothed_indices, fps, 
                                  distance=cfg.PEAK_DISTANCE, height=cfg.PEAK_HEIGHT)
        
        show_final_graph(frame_indices, raw_speeds, smoothed_indices, smoothed, analysis)
    else:
        print("Pas assez de données pour l'analyse.")

if __name__ == "__main__":
    main()