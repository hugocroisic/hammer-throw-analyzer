import matplotlib.pyplot as plt
import numpy as np
import cv2

class DashboardVisualizer:
    def __init__(self, fps):
        self.fps = fps
        # Couleurs pastels pour les zones
        self.colors = ['#e6f2ff', '#fff0e6', '#e6ffe6', '#ffe6f2', '#f2e6ff', '#ffffcc']
        self.labels = []
        self.peaks_data = [] 

        # Configuration HD (DPI=150 rend le texte net)
        self.fig = plt.figure(figsize=(16, 10), dpi=150, constrained_layout=True)
        gs = self.fig.add_gridspec(3, 2, height_ratios=[2, 1.5, 1])
        
        # Titre général
        self.fig.suptitle("Analyse Biomécanique : Marteau", fontsize=16, fontweight='bold')

        # --- Graph 1 : Vitesse (Axe temps) ---
        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax1.set_title("Profil de Vitesse")
        self.ax1.set_ylabel("Vitesse (m/s)")
        self.ax1.set_xlabel("Temps (s)")
        self.ax1.grid(True, alpha=0.3)
        
        # Lignes vides qu'on va remplir
        self.l_raw, = self.ax1.plot([], [], color='blue', alpha=0.2, label='Mesure Brute')
        self.l_smooth, = self.ax1.plot([], [], color='red', linewidth=2.5, label='Vitesse (m/s)')
        self.l_peaks, = self.ax1.plot([], [], "x", color='green', markersize=12, markeredgewidth=2)
        
        # --- Graph 2 : Trajectoire (Face) ---
        self.ax2 = self.fig.add_subplot(gs[0, 1])
        self.ax2.set_title("Trajectoire Spatiale (Face)")
        self.ax2.set_aspect('equal')
        self.ax2.grid(True, alpha=0.3)
        self.l_traj, = self.ax2.plot([], [], color='purple', alpha=0.6, linewidth=2)
        self.scat_peaks = self.ax2.scatter([], [], color='green', s=100, marker='x', zorder=5)
        self.pt_head, = self.ax2.plot([], [], 'o', color='red', markersize=10, markeredgecolor='white')

        # --- Graph 3 : Force/Accélération ---
        self.ax3 = self.fig.add_subplot(gs[1, 0], sharex=self.ax1)
        self.ax3.set_title("Explosivité (Force)")
        self.ax3.set_ylabel("Accélération (m/s²)")
        self.ax3.set_xlabel("Temps (s)")
        self.ax3.grid(True, alpha=0.3)
        self.ax3.axhline(0, color='black', linewidth=1, linestyle='--')
        
        # Courbe orange pour l'accélération
        self.l_acc, = self.ax3.plot([], [], color='orange', linewidth=1.5, label='Accélération')
        # Zone jaune pour la puissance (optionnel mais joli)
        self.poly_power = self.ax3.fill_between([], [], color='gold', alpha=0.3)
        
        self.ax1.legend(loc='upper left')

        # --- Zone de texte (Bas) ---
        self.ax_text = self.fig.add_subplot(gs[2, :])
        self.ax_text.axis('off')
        
        # Textes dynamiques
        self.txt_phase = self.ax_text.text(0.02, 0.7, "", fontsize=14, color='#333', fontweight='bold')
        self.txt_infos = self.ax_text.text(0.02, 0.4, "", fontsize=12, family='monospace')

        self.init_zones = False
        self.annotations = []

    def pre_compute_zones_and_labels(self, analysis, frame_indices, smoothed, accel, power, pos):
        # On pré-calcule les zones colorées pour ne pas le faire à chaque frame
        if not analysis.get("peaks_indices"):
            return

        p_idxs = analysis["peaks_indices"]
        
        # Noms des phases
        self.labels = []
        for i in range(len(p_idxs)):
            if i < 2: nom = f"M{i+1}" # Moulinet
            else: nom = f"T{i-2+1}"  # Tour
            self.labels.append(nom)

        # Dessin des zones colorées (converties en secondes)
        start_frame = frame_indices[0]
        
        for i, peak_frame in enumerate(p_idxs):
            # Conversion en secondes
            t1 = start_frame / self.fps
            t2 = peak_frame / self.fps
            
            c = self.colors[i % len(self.colors)]
            
            # On dessine sur Vitesse et Accélération
            self.ax1.axvspan(t1, t2, color=c, alpha=0.6, zorder=0)
            self.ax3.axvspan(t1, t2, color=c, alpha=0.6, zorder=0)
            
            # Petit label en haut
            self.ax1.text((t1+t2)/2, self.ax1.get_ylim()[1]*0.9, self.labels[i], 
                          ha='center', fontsize=10, fontweight='bold', color='#555')
            
            start_frame = peak_frame

        # On stocke les données des pics avec le temps associé
        self.peaks_data = []
        for i, idx in enumerate(p_idxs):
            try:
                # On trouve l'index dans la liste lissée
                idx_local = np.where(np.array(frame_indices) == idx)[0][0]
                
                self.peaks_data.append({
                    'time': idx / self.fps,
                    'val': smoothed[idx_local],
                    'label': self.labels[i]
                })
            except: pass
            
        self.init_zones = True

    def update_and_get_image(self, current_frame, 
                             idx_raw, val_raw, 
                             idx_smooth, val_smooth, 
                             pos, acc, pow, analysis):
        
        # --- 1. Conversion Temps (Crucial) ---
        t_raw = np.array(idx_raw) / self.fps
        t_smooth = np.array(idx_smooth) / self.fps
        
        # --- 2. Mise à jour courbes ---
        self.l_raw.set_data(t_raw, val_raw)
        self.l_smooth.set_data(t_smooth, val_smooth)
        
        # Accélération (Attention aux tailles)
        t_acc = t_smooth[:len(acc)]
        self.l_acc.set_data(t_acc, acc)
        
        # Puissance (Fill between)
        self.poly_power.remove()
        self.poly_power = self.ax3.fill_between(t_acc, pow[:len(t_acc)], color='gold', alpha=0.3)

        # --- 3. Mise à jour axes (Scrolling) ---
        # On affiche tout le mouvement sur l'axe X
        if len(t_raw) > 0:
            max_t = max(t_raw[-1], 2.0)
            self.ax1.set_xlim(t_raw[0], max_t * 1.05)
            self.ax3.set_xlim(t_raw[0], max_t * 1.05)
            
            # Y auto-scale
            max_v = max(np.max(val_raw), 1.0)
            self.ax1.set_ylim(0, max_v * 1.2)
            
            if len(acc) > 0:
                max_a = max(np.max(np.abs(acc)), 1.0)
                self.ax3.set_ylim(-max_a*1.1, max_a*1.1)

        # --- 4. Trajectoire ---
        if len(pos) > 0:
            px = [p[0] for p in pos]
            py = [-p[1] for p in pos] # Inversion Y classique
            self.l_traj.set_data(px, py)
            self.pt_head.set_data([px[-1]], [py[-1]])
            
            # Ajustement vue
            self.ax2.set_xlim(min(px)-0.2, max(px)+0.2)
            self.ax2.set_ylim(min(py)-0.2, max(py)+0.2)

        # --- 5. Annotations et Pics ---
        if self.init_zones:
            # On affiche les croix des pics DÉJÀ passés
            current_t = current_frame / self.fps
            passed = [p for p in self.peaks_data if p['time'] <= current_t]
            
            if passed:
                self.l_peaks.set_data([p['time'] for p in passed], [p['val'] for p in passed])
                
                # Info textuelle en bas
                last = passed[-1]
                self.txt_phase.set_text(f"PHASE : {last['label']}")
                self.txt_infos.set_text(f"Vitesse Pic : {last['val']:.2f} m/s")
            else:
                self.txt_phase.set_text("DÉPART")
                self.txt_infos.set_text("Accélération initiale...")

        # Rendu en image pour la vidéo
        self.fig.canvas.draw()
        img = np.array(self.fig.canvas.buffer_rgba())
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

    def close(self):
        plt.close(self.fig)

# --- FONCTION DASHBOARD STATIQUE ---
def show_static_dashboard(frame_indices, raw_speeds, smoothed_indices, smoothed_speeds, 
                          hand_positions, accelerations, analysis_data,
                          fps=25, athlete_height=1.70): # fps nécessaire pour l'axe temps
    """
    Affiche le tableau de bord final avec axe Temporel et statistiques complètes.
    ATTENTION : Suppose que les données sont DÉJÀ converties en m/s par le main.py.
    """
    phase_colors = ['#e6f2ff', '#fff0e6', '#e6ffe6', '#ffe6f2', '#f2e6ff', '#ffffcc']
    
    # --- CONVERSION TEMPS ---
    times_raw = np.array(frame_indices) / fps
    times_smooth = np.array(smoothed_indices) / fps
    
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Rapport de Performance : Marteau (Unités Réelles)", fontsize=16, fontweight='bold')

    # 1. Vitesse (X = Secondes)
    ax_speed = axs[0, 0]
    ax_speed.plot(times_raw, raw_speeds, color='cornflowerblue', alpha=0.4, label='Vitesse Brute')
    ax_speed.plot(times_smooth, smoothed_speeds, color='red', linewidth=2, label='Vitesse (m/s)')
    
    peaks_idxs = analysis_data.get("peaks_indices", [])
    peaks_vals = analysis_data.get("peaks_values", [])

    # Calcul des zones et affichage
    if peaks_idxs and len(frame_indices) > 0:
        start_frame = frame_indices[0]
        
        for i, peak_frame in enumerate(peaks_idxs):
            if i < 2: label = f"M{i+1}"
            else: label = f"T{i-2+1}"
            
            color = phase_colors[i % len(phase_colors)]
            
            # Conversion frames -> secondes pour le rectangle
            start_t = start_frame / fps
            end_t = peak_frame / fps
            
            ax_speed.axvspan(start_t, end_t, color=color, alpha=0.5, zorder=0)
            axs[1, 0].axvspan(start_t, end_t, color=color, alpha=0.5, zorder=0)
            
            # Label
            y_pos = max(raw_speeds) if raw_speeds else 1
            ax_speed.text((start_t + end_t)/2, y_pos*1.02, label, ha='center', fontsize=9, fontweight='bold')
            
            start_frame = peak_frame # Le début du prochain tour est la fin de celui-ci

        # Croix vertes sur les pics (X = secondes)
        peaks_times = np.array(peaks_idxs) / fps
        ax_speed.plot(peaks_times, peaks_vals, "x", color='green', markersize=10, markeredgewidth=3, zorder=5)

    ax_speed.set_title("Profil de Vitesse (m/s)", fontweight='bold')
    ax_speed.set_ylabel("Vitesse (m/s)")
    ax_speed.set_xlabel("Temps (s)") # <--- CHANGEMENT
    ax_speed.legend(loc='upper left')
    ax_speed.grid(True, alpha=0.3)

    # 2. Trajectoire
    ax_traj = axs[0, 1]
    if hand_positions:
        px = [p[0] for p in hand_positions]
        py = [-p[1] for p in hand_positions]
        ax_traj.plot(px, py, 'purple', alpha=0.7)
        ax_traj.plot(px[0], py[0], 'o', color='green', label='Départ')
        ax_traj.plot(px[-1], py[-1], 'o', color='red', label='Lâcher')
        ax_traj.set_aspect('equal')
        ax_traj.set_title("Trajectoire Spatiale", fontweight='bold')
        ax_traj.legend()
        ax_traj.axis('off')

    # 3. Accélération (X = Secondes)
    ax_acc = axs[1, 0]
    if len(accelerations) > 0:
        # On coupe times_smooth pour matcher la taille (parfois accel est plus court de 1)
        t_acc = times_smooth[:len(accelerations)]
        ax_acc.plot(t_acc, accelerations, 'orange', linewidth=1.5)
        ax_acc.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax_acc.set_title("Explosivité / Force", fontweight='bold')
        ax_acc.set_ylabel("Accélération (m/s²)")
        ax_acc.set_xlabel("Temps (s)") # <--- CHANGEMENT
        ax_acc.grid(True, alpha=0.3)

    # 4. Stats (Tableau Complet)
    ax_stats = axs[1, 1]
    ax_stats.axis('off')
    
    max_v = np.max(raw_speeds) if len(raw_speeds) > 0 else 0
    mean_v = np.mean(raw_speeds) if len(raw_speeds) > 0 else 0
    max_a = np.max(accelerations) if len(accelerations) > 0 else 0
    
    stats_data = analysis_data.get("stats", {})

    txt = "📊 SYNTHÈSE (CALIBRÉE):\n"
    txt += "───────────────────────\n"
    txt += f"• Vitesse Max     : {max_v:.2f} m/s\n"
    txt += f"• Vitesse Moyenne : {mean_v:.2f} m/s\n"
    txt += f"• Explosivité Max : {max_a:.2f} m/s²\n\n"

    txt += "⏱️ DÉTAIL PAR PHASE :\n"
    txt += "──────────────────────────────────────────────\n"
    # En-tête enrichi
    txt += f"{'Phase':<12} | {'Durée':<6} | {'V. Max':<8} | {'V. Fin':<8}\n"
    txt += ("-" * 12) + "-+-" + ("-" * 6) + "-+-" + ("-" * 8) + "-+-" + ("-" * 8) + "\n"

    # --- RECALCUL ROBUSTE DES DURÉES ET VITESSES LOCALES ---
    if peaks_idxs and len(peaks_idxs) > 0:
        # On commence depuis le début des données (Moulinet 1 start)
        current_start_frame = frame_indices[0]
        
        for i, peak_frame in enumerate(peaks_idxs):
            if i < 2: label = f"M{i+1}"
            else: label = f"T{i-2+1}"
            
            # 1. Calcul Durée (Fin - Début)
            duration = (peak_frame - current_start_frame) / fps
            
            # 2. Vitesse de Fin (C'est la valeur du pic)
            end_speed = peaks_vals[i]
            
            # 3. Vitesse Min durant ce tour (Le creux)
            # On cherche les données entre start et end
            # Conversion indices frame -> indices liste
            try:
                # On prend une tranche approximative dans les données lissées
                idx_start = max(0, int(current_start_frame - frame_indices[0]))
                idx_end = max(0, int(peak_frame - frame_indices[0]))
                
                # Protection bounds
                if idx_end > len(smoothed_speeds): idx_end = len(smoothed_speeds)
                if idx_start >= idx_end: 
                    min_speed = 0
                else:
                    segment = smoothed_speeds[idx_start:idx_end]
                    max_speed = np.max(segment) if len(segment) > 0 else 0
            except:
                max_speed = 0

            # Affichage ligne
            txt += f"{label:<12} | {duration:<5.2f}s | {max_speed:<8.2f} | {end_speed:<8.2f}\n"
            
            # Mise à jour pour le tour suivant
            current_start_frame = peak_frame

    ax_stats.text(0.05, 0.95, txt, fontsize=10, family='monospace', va='top')
    plt.tight_layout()
    plt.show()