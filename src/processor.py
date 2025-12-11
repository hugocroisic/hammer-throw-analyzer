import numpy as np
import math
from scipy.signal import find_peaks

def calculate_distance(p1, p2):
    """Calcule la distance Euclidienne entre deux points (x, y)."""
    if p1 is None or p2 is None:
        return 0
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_acceleration(speeds):
    """Calcule l'accélération (la variation de la vitesse)."""
    # L'accélération est la différence entre la vitesse actuelle et la précédente
    if not speeds:
        return []
    
    # np.diff calcule [v2-v1, v3-v2, ...]
    acc = np.diff(speeds)
    
    # On rajoute un 0 au début pour garder la même taille de liste que les vitesses
    return np.concatenate(([0], acc))

def smooth_data(data, window_size=5):
    """Applique une moyenne mobile pour lisser la courbe."""
    if len(data) < window_size:
        return data
    return [sum(data[i:i+window_size])/window_size for i in range(len(data)-window_size+1)]

def analyze_phases(smoothed_speeds, frame_indices, fps, distance=10, height=0.02):
    """Détecte les pics et sépare les phases (Moulinets vs Tours)."""
    peaks, _ = find_peaks(smoothed_speeds, distance=distance, height=height)
    
    # On récupère les indices réels et les valeurs
    peak_frames = [frame_indices[i] for i in peaks]
    peak_values = [smoothed_speeds[i] for i in peaks]
    
    analysis = {
        "peaks_indices": peak_frames,
        "peaks_values": peak_values,
        "moulinets": [],
        "tours": [],
        "stats": {}
    }

    # Logique métier : 2 derniers moulinets, 4 derniers tours
    if len(peak_frames) >= 6:
        moulinets_val = peak_values[-6:-4]
        tours_val = peak_values[-4:]
        
        avg_moulinet = np.mean(moulinets_val)
        avg_tour = np.mean(tours_val)
        
        analysis["moulinets"] = moulinets_val
        analysis["tours"] = tours_val
        analysis["stats"] = {
            "avg_speed_moulinet": avg_moulinet,
            "avg_speed_tour": avg_tour,
            "progression_pct": ((avg_tour - avg_moulinet)/avg_moulinet)*100
        }
        
        # Calcul des durées des tours
        durations = []
        frames_peaks = peak_frames[-4:]
        for i in range(len(frames_peaks)-1):
            dur = (frames_peaks[i+1] - frames_peaks[i]) / fps
            durations.append(dur)
        analysis["stats"]["durations"] = durations

    return analysis

def calculate_power(smoothed_speeds, accelerations):
    """
    Calcule un indice de puissance relative (P = Vitesse * Accélération).
    On utilise des valeurs absolues pour l'accélération car on veut la magnitude de la force déployée.
    """
    # On s'assure que les deux tableaux ont la même taille
    min_len = min(len(smoothed_speeds), len(accelerations))
    speeds = np.array(smoothed_speeds[:min_len])
    accels = np.array(accelerations[:min_len])
    
    # Puissance = Vitesse * Accélération
    power = speeds * accels
    
    # Pour l'affichage, on peut filtrer les valeurs négatives si on veut seulement la "poussée"
    # power = np.where(power < 0, 0, power) 
    
    return power.tolist()