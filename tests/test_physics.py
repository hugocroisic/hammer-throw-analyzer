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


def test_calc_x_factor():
    # Simulation 1 : Épaules et hanches parfaitement alignées à l'horizontale
    slx, sly, srx, sry = np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([0.0])
    hlx, hly, hrx, hry = np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([0.0])

    assert np.allclose(calc_x_factor(slx, sly, srx, sry, hlx, hly, hrx, hry), [0.0])

    # Simulation 2 : Hanches tournées de 90° par rapport aux épaules
    # Vecteur hanche pointe vers le haut (0,1) au lieu de la droite (1,0)
    hlx2, hly2, hrx2, hry2 = np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0])

    assert np.allclose(calc_x_factor(slx, sly, srx, sry, hlx2, hly2, hrx2, hry2), [90.0])
