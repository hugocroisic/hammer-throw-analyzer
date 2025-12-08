# main.py
import cv2
import src.config as cfg
from src.detector import PoseDetector
from src.processor import calculate_distance, calculate_acceleration, smooth_data, analyze_phases
from src.visualizer import show_final_dashboard
from src.exporter import VideoExporter 

def main():
    # 1. Initialisation
    video = cv2.VideoCapture(cfg.VIDEO_PATH)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    print(f"FPS détecté : {fps}")
    
    detector = PoseDetector(complexity=cfg.MODEL_COMPLEXITY)

    # Variables d'état
    raw_speeds = []
    frame_indices = []
    hand_positions = []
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

            # Sauvegarde de la position de la main
            if current_pos:
                hand_positions.append(current_pos)
            elif hand_positions:
                # Si on perd le tracking une frame, on garde la dernière position connue
                hand_positions.append(hand_positions[-1])
            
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

    # 5. Post-traitement et Export Vidéo
    if len(raw_speeds) > 20:
        # --- A. PRÉPARATION DES DONNÉES COMPLÈTES ---
        smoothed = smooth_data(raw_speeds, cfg.SMOOTHING_WINDOW)
        smoothed_indices = frame_indices[cfg.SMOOTHING_WINDOW-1:]
        
        accelerations = calculate_acceleration(smoothed)
        if len(accelerations) > len(smoothed_indices):
            accelerations = accelerations[:len(smoothed_indices)]
            
        positions_plot = hand_positions[cfg.SMOOTHING_WINDOW-1:]
        
        analysis = analyze_phases(smoothed, smoothed_indices, fps, 
                                  distance=cfg.PEAK_DISTANCE, height=cfg.PEAK_HEIGHT)
        
        # --- B. DÉMARRAGE DE L'EXPORT ---
        print("\n--- Démarrage de la génération vidéo (Cela peut prendre du temps) ---")
        
        # On rouvre la vidéo pour la lire depuis le début
        video = cv2.VideoCapture(cfg.VIDEO_PATH)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        exporter = VideoExporter("resultat_final.mp4", fps, (width, height))
        
        frame_idx = 0
        
        while True:
            ret, frame = video.read()
            if not ret: break
            frame_idx += 1
            
            # --- CONDITION D'ARRÊT INTELLIGENTE ---
            # Si on dépasse la dernière frame analysée, on coupe !
            if frame_indices and frame_idx > frame_indices[-1]:
                print(f"Fin de l'action atteinte (Frame {frame_idx}). Arrêt de l'export.")
                break
            
            # --- C. EFFET "LIVE" : DÉCOUPAGE DES DONNÉES ---
            # On ne garde que les données dont l'indice de frame est <= frame actuelle
            
            # 1. Filtre sur les données brutes
            mask_raw = [i <= frame_idx for i in frame_indices]
            nb_raw = sum(mask_raw)
            cur_raw_indices = frame_indices[:nb_raw]
            cur_raw_speeds = raw_speeds[:nb_raw]
            
            # 2. Filtre sur les données lissées (et accélération/positions)
            mask_smooth = [i <= frame_idx for i in smoothed_indices]
            nb_smooth = sum(mask_smooth)
            
            cur_smooth_indices = smoothed_indices[:nb_smooth]
            cur_smooth_speeds = smoothed[:nb_smooth]
            cur_accel = accelerations[:nb_smooth]
            cur_positions = positions_plot[:nb_smooth]
            
            # 3. Génération du graphique pour cet instant T
            graph_img = show_final_dashboard(
                cur_raw_indices, cur_raw_speeds,
                cur_smooth_indices, cur_smooth_speeds,
                cur_positions, cur_accel,
                analysis
            )
            
            # --- D. ASSEMBLAGE ---
            exporter.write_frame(frame, graph_img)
            
            # Petit feedback visuel en console tous les 30 frames
            if frame_idx % 30 == 0:
                print(f"Traitement frame {frame_idx}...")

        exporter.release()
        video.release()
        print("\n✅ Terminé ! Vidéo sauvegardée sous 'resultat_final.mp4'")
        
    else:
        print("Pas assez de données pour l'analyse.")

if __name__ == "__main__":
    main()