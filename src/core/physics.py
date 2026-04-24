import numpy as np


def calc_distance_1d(x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray) -> np.ndarray:
    """Permet de calculer la distance euclidienne entre deux points (proxy pour le Rayon)."""
    dx = x2 - x1
    dy = y2 - y1
    return np.sqrt(dx**2 + dy**2).astype(np.float32)


def calc_speed_1d(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Permet de calculer la vitesse tangentielle (norme du vecteur vitesse en px/s)."""
    dt = np.mean(np.diff(t)) if t.size > 1 else 1.0
    if dt == 0:
        dt = 1e-6
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    return np.sqrt(vx**2 + vy**2).astype(np.float32)


def calc_vector_angle_deg(
    x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray
) -> np.ndarray:
    """Permet de calculer l'angle absolu (en degrés) d'un vecteur par rapport à l'horizontale."""
    dx = x2 - x1
    dy = y2 - y1
    # Utilisation de arctan2 pour avoir l'angle complet [-pi, pi]
    angles_rad = np.arctan2(dy, dx)
    return np.degrees(angles_rad).astype(np.float32)


def calc_x_factor(
    shoulder_l_x: np.ndarray,
    shoulder_l_y: np.ndarray,
    shoulder_r_x: np.ndarray,
    shoulder_r_y: np.ndarray,
    hip_l_x: np.ndarray,
    hip_l_y: np.ndarray,
    hip_r_x: np.ndarray,
    hip_r_y: np.ndarray,
) -> np.ndarray:
    """Permet de calculer le X-Factor (différentiel de torsion hanches - épaules)."""
    # 1. Calcul des vecteurs
    dx_s = shoulder_r_x - shoulder_l_x
    dy_s = shoulder_r_y - shoulder_l_y

    dx_h = hip_r_x - hip_l_x
    dy_h = hip_r_y - hip_l_y

    # 2. atan2 donne des radians strictement dans [-pi, pi]
    angle_s_rad = np.arctan2(dy_s, dx_s)
    angle_h_rad = np.arctan2(dy_h, dx_h)

    # 3. Différence brute en radians
    diff_rad = angle_h_rad - angle_s_rad

    # 4. UNWRAP : La magie temporelle !
    # Corrige les discontinuités de +/- 2*pi pour rendre la courbe parfaitement lisse.
    diff_rad_unwrapped = np.unwrap(diff_rad)

    # 5. Conversion en degrés pour le coach
    return np.degrees(diff_rad_unwrapped).astype(np.float32)
