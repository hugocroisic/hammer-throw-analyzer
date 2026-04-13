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
    """Permet de calculer le X-Factor (différentiel de torsion hanches - épaules).

    Vecteur épaule : épaule gauche -> épaule droite
    Vecteur hanche : hanche gauche -> hanche droite
    """
    angle_shoulders = calc_vector_angle_deg(shoulder_l_x, shoulder_l_y, shoulder_r_x, shoulder_r_y)
    angle_hips = calc_vector_angle_deg(hip_l_x, hip_l_y, hip_r_x, hip_r_y)

    # Différence d'angle
    diff = angle_hips - angle_shoulders

    # Normaliser la différence entre -180 et 180 degrés
    # (pour éviter les sauts bizarres si on passe de 359° à 1°)
    diff = (diff + 180) % 360 - 180

    return diff.astype(np.float32)
