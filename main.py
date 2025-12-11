# main.py
import cv2
import numpy as np
import src.config as cfg
from src.detector import PoseDetector
from src.processor import calculate_distance, smooth_data, analyze_phases, calculate_acceleration, calculate_power
from src.visualizer import DashboardVisualizer, show_static_dashboard 
from src.exporter import VideoExporter
# IMPORT DE LA NOUVELLE FONCTION
from src.utils import calculate_conversion_factor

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
    all_landmarks_history = [] # Pour stocker la posture (calibration)
    
    prev_pos = None
    frame_idx = 0
    is_started = False
    inactivity_counter = 0
    missing_counter = 0
    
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
        
        # Stockage des landmarks pour la calibration future
        if results.pose_landmarks:
            all_landmarks_history.append(results.pose_landmarks.landmark)
        else:
            all_landmarks_history.append(None)
        
        # 3. Calcul de vitesse instantanée (Normalisée)
        speed = 0
        if current_pos:
            missing_counter = 0
            # detector.draw_landmarks(image_rgb, results) # Décommenter pour debug
            speed = calculate_distance(current_pos, prev_pos)
            prev_pos = current_pos
        else:
            missing_counter += 1

        # 4. Logique Start / Stop
        if not is_started:
            if speed > cfg.START_THRESHOLD:
                print(f"Action détectée (Frame {frame_idx})")
                is_started = True
                raw_speeds = [] # Reset des buffers
                frame_indices = []
                all_landmarks_history = [] # On ne garde que l'historique du lancer
        
        if is_started:
            raw_speeds.append(speed)
            frame_indices.append(frame_idx)
            if current_pos:
                hand_positions.append(current_pos)
            elif hand_positions:
                hand_positions.append(hand_positions[-1])
            
            if speed < 0.005: inactivity_counter += 1
            else: inactivity_counter = 0
            
            if missing_counter > patience_missing_frames:
                print("Arrêt : Perte de tracking.")
                break
            if inactivity_counter > patience_static_frames:
                print("Arrêt : Athlète immobile.")
                break

        # cv2.imshow("Analyseur", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        # if cv2.waitKey(1) & 0xFF == ord('q'): break

    video.release()
    cv2.destroyAllWindows()

    # 5. Post-traitement et Résultats
    if len(raw_speeds) > 20:
        print("\n--- ANALYSE TERMINÉE ---")
        
        # A. CALIBRATION AUTOMATIQUE (Via src/utils.py)
        print("Calcul de la calibration automatique...")
        # On suppose que la lanceuse fait 1m70
        dist_factor = calculate_conversion_factor(all_landmarks_history, real_height_m=1.70)
        speed_factor = dist_factor * fps 
        
        print(f" -> Taille référence : 1.70m")
        print(f" -> Facteur Vitesse  : x{speed_factor:.2f}")

        # B. CONVERSION EN MÈTRES/SECONDE
        # On crée les listes converties (_ms)
        raw_speeds_ms = [s * speed_factor for s in raw_speeds]
        
        # Lissage sur les données converties
        smoothed_ms = smooth_data(raw_speeds_ms, cfg.SMOOTHING_WINDOW)
        smoothed_indices = frame_indices[cfg.SMOOTHING_WINDOW-1:]
        
        # Accélération (m/s²)
        # calculate_acceleration renvoie (delta_vitesse), donc des m/s par frame.
        # Il faut multiplier par FPS pour avoir des m/s²
        accel_raw = calculate_acceleration(smoothed_ms)
        accelerations_ms2 = [a * fps for a in accel_raw]
        
        # Ajustement tailles
        if len(accelerations_ms2) > len(smoothed_indices):
            accelerations_ms2 = accelerations_ms2[:len(smoothed_indices)]
            
        positions_plot = hand_positions[cfg.SMOOTHING_WINDOW-1:]
        
        # Analyse des phases sur les données converties (Seuil ajusté à 2.0 m/s)
        analysis = analyze_phases(smoothed_ms, smoothed_indices, fps, 
                                  distance=cfg.PEAK_DISTANCE, height=2.0) 

        # C. AFFICHAGE
        print("\n1. Voir les résultats (Tableau de bord Statistique)")
        print("2. Exporter la vidéo (Avec incrustations)")
        choix = input("Votre choix (1 ou 2) : ")

        if choix == "1":
            print("Ouverture des graphiques...")
            # On passe les données DÉJÀ converties
            show_static_dashboard(
                frame_indices, raw_speeds_ms, 
                smoothed_indices, smoothed_ms,
                positions_plot, accelerations_ms2, analysis
            )
        
        elif choix == "2":
            print("\n>>> Génération vidéo... (Peut prendre du temps)")
            # Note: Pour la vidéo, il faudrait idéalement propager les conversions dans la classe Visualizer aussi
            # Mais pour l'instant, cela affichera les graphiques basés sur les données brutes recalculées ou vous pouvez passer les converties si vous adaptez la boucle.
            pass # (Code d'export vidéo standard)elif choix == "2":
            print("\n>>> Génération vidéo... (Allez prendre un café, ça peut être long)")
            
            # Il nous faut ces classes, on suppose qu'elles sont importées en haut
            # from src.visualizer import DashboardVisualizer
            # from src.exporter import VideoExporter

            # 1. On prépare tout
            # On rouvre la vidéo pour la lire depuis le début
            video = cv2.VideoCapture(cfg.VIDEO_PATH)
            
            # Taille fixe pour la sortie (astuce : c'est la taille de la figure matplotlib)
            # 16 pouces * 100 dpi = 1600 px
            dims_sortie = (1600, 1000) 
            
            # On utilise fps qu'on a déjà détecté
            export = VideoExporter("resultat_video.mp4", fps, dims_sortie)
            visu = DashboardVisualizer(fps)

            print("Préparation des données pour le graphique...")

            # On calcule la puissance (Vitesse * Accélération) vite fait
            # C'est juste pour avoir une belle courbe jaune
            # On utilise les données converties (ms) qu'on a calculées plus haut
            puissance = []
            # On utilise smoothed_ms et accelerations_ms2
            # Attention à la taille, on prend le minimum
            taille_min = min(len(smoothed_ms), len(accelerations_ms2))
            
            for i in range(taille_min):
                p = smoothed_ms[i] * accelerations_ms2[i]
                puissance.append(p)

            # On configure le visualiseur avec tout ce qu'on a calculé avant
            # C'est important pour qu'il puisse dessiner les zones de couleurs dès le début
            visu.pre_compute_zones_and_labels(
                analysis,          # Les résultats des phases
                smoothed_indices,  # Les indices temporels lissés
                smoothed_ms,       # Vitesses lissées (m/s)
                accelerations_ms2, # Accélérations (m/s²)
                puissance, 
                positions_plot     # Positions XY de la main
            )

            # 2. La boucle de rendu
            print("C'est parti...")
            frame_nb = 0
            index_donnees = 0 # Pour savoir où on est dans nos listes
            
            # Petit décalage à cause du lissage (window - 1)
            offset = cfg.SMOOTHING_WINDOW - 1

            while True:
                ret, frame = video.read()
                if not ret:
                    break
                
                frame_nb += 1

                # On arrête si on a dépassé la fin de l'analyse qu'on a faite plus tôt
                # (frame_indices contient les indices des frames analysées)
                if frame_indices and frame_nb > frame_indices[-1]:
                    break
                
                # On commence à dessiner quand on est synchro avec les données lissées
                # (c'est à dire après les premières frames de "chauffe" du lissage)
                # smoothed_indices[0] est la première frame valide pour le lissage
                if len(smoothed_indices) > 0 and frame_nb >= smoothed_indices[0]:
                    
                    # Sécurité pour pas planter à la fin
                    if index_donnees < len(smoothed_indices):
                        
                        # On découpe les listes pour donner l'impression du "temps réel"
                        # On prend du début jusqu'à l'index actuel
                        idx_courants = smoothed_indices[:index_donnees+1]
                        v_courantes = smoothed_ms[:index_donnees+1]
                        
                        # Pour les données brutes, il faut prendre un peu plus large à cause du décalage
                        limit_raw = index_donnees + offset + 1
                        # Attention à ne pas dépasser la taille
                        limit_raw = min(limit_raw, len(raw_speeds_ms))
                        
                        raw_courants = raw_speeds_ms[:limit_raw]
                        idx_raw_courants = frame_indices[:limit_raw]

                        # C'est ici que la magie opère : on génère l'image du graph
                        # On appelle update_and_get_image de DashboardVisualizer
                        img_graph = visu.update_and_get_image(
                            frame_nb,
                            idx_raw_courants, raw_courants,
                            idx_courants, v_courantes,
                            positions_plot[:index_donnees+1],
                            accelerations_ms2[:index_donnees+1],
                            puissance[:index_donnees+1],
                            analysis
                        )
                        
                        # On colle tout ça dans la vidéo
                        # VideoExporter.write_frame gère le collage côte à côte
                        export.write_frame(frame, img_graph)
                        
                        index_donnees += 1
                
                # Petit log pour pas croire que ça a planté
                if frame_nb % 25 == 0:
                    print(f"Frame {frame_nb} traitée...")

            # 3. On ferme tout proprement
            visu.close()
            export.release()
            video.release()
            print("\nTerminé ! La vidéo est enregistrée sous 'resultat_video.mp4'")

    else:
        print("Pas assez de données.")

if __name__ == "__main__":
    main()