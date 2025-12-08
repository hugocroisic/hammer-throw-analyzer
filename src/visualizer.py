import matplotlib.pyplot as plt
import cv2
import numpy as np

def show_final_dashboard(frame_indices, raw_speeds, smoothed_indices, smoothed_speeds, 
                         hand_positions, accelerations, analysis_data):
    """Affiche un tableau de bord complet avec Vitesse, Trajectoire et Accélération."""
    
    # Création d'une grille 2x2
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Analyse Biomécanique Complète", fontsize=16)

    # --- 1. VITESSE (En haut à gauche) ---
    ax_speed = axs[0, 0]
    ax_speed.plot(frame_indices, raw_speeds, color='cornflowerblue', alpha=0.4, label='Brute')
    ax_speed.plot(smoothed_indices, smoothed_speeds, color='red', linewidth=2, label='Tendance')
    # Les pics
    if analysis_data.get("peaks_indices"):
        ax_speed.plot(analysis_data["peaks_indices"], analysis_data["peaks_values"], 
                 "x", color='green', markersize=10, markeredgewidth=3)
    ax_speed.set_title("Vitesse des mains")
    ax_speed.legend()
    ax_speed.grid(True, alpha=0.5)

    # --- 2. TRAJECTOIRE (En haut à droite) ---
    ax_traj = axs[0, 1]
    # Séparation X et Y
    if hand_positions:
        pos_x = [p[0] for p in hand_positions]
        pos_y = [p[1] for p in hand_positions]
        
        # On inverse Y car dans une image, le 0 est en haut
        ax_traj.plot(pos_x, [-y for y in pos_y], color='purple', alpha=0.7)
        # Marqueurs début/fin
        ax_traj.plot(pos_x[0], -pos_y[0], 'o', color='green', label='Début')
        ax_traj.plot(pos_x[-1], -pos_y[-1], 'o', color='red', label='Fin')
    
    ax_traj.set_title("Trajectoire Spatiale (Vue de face)")
    ax_traj.set_aspect('equal') # Indispensable pour voir si le cercle est rond
    ax_traj.grid(True, alpha=0.5)
    ax_traj.legend()

    # --- 3. ACCÉLÉRATION (En bas à gauche) ---
    ax_acc = axs[1, 0]
    # On trace l'accélération correspondant aux données lissées
    ax_acc.plot(smoothed_indices, accelerations, color='orange', linewidth=1.5)
    ax_acc.axhline(0, color='black', linewidth=0.8) # Ligne zéro
    ax_acc.set_title("Force Explosive (Accélération)")
    ax_acc.grid(True, alpha=0.5)

    # --- 4. STATISTIQUES (En bas à droite) ---
    ax_text = axs[1, 1]
    ax_text.axis('off')
    stats = analysis_data.get("stats", {})
    
    info_text = "RÉSULTATS :\n\n"
    if stats:
        progression = stats.get('progression_pct', 0)
        info_text += f"Progression Vitesse : {progression:+.1f}%\n\n"
        for i, dur in enumerate(stats.get('durations', [])):
            info_text += f"Tour {i+1} : {dur:.2f} s\n"
    else:
        info_text += "Pas assez de données pour les stats."
        
    ax_text.text(0.1, 0.5, info_text, fontsize=12, family='monospace')

    plt.tight_layout() 

    #plt.show()

    # --- NOUVEAU BLOC D'EXPORT ---
    
    # 1. On force le dessin sur le canvas virtuel (en mémoire RAM)
    fig.canvas.draw()
    
    # 2. On récupère les pixels sous forme de tableau NumPy
    # (Matplotlib génère du RGBA : Rouge, Vert, Bleu, Transparence)
    img_rgba = np.array(fig.canvas.buffer_rgba())
    
    # 3. On convertit pour OpenCV (qui veut du BGR sans transparence)
    img_bgr = cv2.cvtColor(img_rgba, cv2.COLOR_RGBA2BGR)
    
    # 4. On ferme la figure pour libérer la mémoire (très important en boucle !)
    plt.close(fig)
    
    return img_bgr