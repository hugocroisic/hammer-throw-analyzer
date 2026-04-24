import numpy as np
from src.core.physics import calc_distance_1d, calc_speed_1d, calc_x_factor


def test_calc_distance():
    x1, y1 = np.array([0.0, 0.0]), np.array([0.0, 0.0])
    x2, y2 = np.array([3.0, 0.0]), np.array([0.0, 4.0])

    d = calc_distance_1d(x1, y1, x2, y2)

    # Doit valoir 3 (distance horizontale) et 4 (distance verticale)
    assert np.allclose(d, [3.0, 4.0])


def test_calc_speed_constant_motion():
    t = np.array([0.0, 1.0, 2.0])
    x = np.array([0.0, 10.0, 20.0])  # Avance de 10px par seconde
    y = np.array([0.0, 0.0, 0.0])

    v = calc_speed_1d(x, y, t)

    assert np.allclose(v, [10.0, 10.0, 10.0])


def test_calc_x_factor_unwrap_no_spikes():
    """
    Test synthétique : l'athlète tourne sur lui-même de manière continue.

    L'angle relatif passe de 178° à -178° (soit physiquement 182°).
    Sans unwrap, on aurait un saut visuel à -178°.
    Avec unwrap, la courbe doit continuer logiquement à 182°.
    """
    # Epaules fixes horizontales (angle 0°) sur 2 frames
    slx, sly = np.array([0.0, 0.0]), np.array([0.0, 0.0])
    srx, sry = np.array([1.0, 1.0]), np.array([0.0, 0.0])

    # Hanches qui tournent : Frame 1 = 178°, Frame 2 = -178° (qui est en fait 182°)
    rad_178 = np.radians(178)
    rad_m178 = np.radians(-178)

    hlx, hly = np.array([0.0, 0.0]), np.array([0.0, 0.0])
    hrx = np.array([np.cos(rad_178), np.cos(rad_m178)])
    hry = np.array([np.sin(rad_178), np.sin(rad_m178)])

    x_factor = calc_x_factor(slx, sly, srx, sry, hlx, hly, hrx, hry)

    # Vérification : Continuité parfaite !
    assert np.allclose(x_factor[0], 178.0)
    assert np.allclose(x_factor[1], 182.0)  # Et non pas -178.0 !
