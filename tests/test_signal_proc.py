import numpy as np
from src.core.landmarks import LEFT_HIP, RIGHT_WRIST
from src.core.signal_proc import (
    butter_lowpass_filtfilt_1d,
    clean_all_landmarks,
    clean_landmark_xy,
    fill_gaps_spline_1d,
    mask_low_visibility,
)


def test_fill_gaps_spline_fills_small_gap_only():
    # signal simple linéaire
    x = np.linspace(0, 10, 50, dtype=np.float32)

    # trou court (5 frames) -> doit être comblé si gap_max >= 5
    x_small = x.copy()
    x_small[10:15] = np.nan
    y_small = fill_gaps_spline_1d(x_small, gap_max=10)
    assert not np.isnan(y_small[10:15]).any()

    # trou long (12 frames) -> ne doit pas être comblé si gap_max=10
    x_long = x.copy()
    x_long[20:32] = np.nan
    y_long = fill_gaps_spline_1d(x_long, gap_max=10)
    assert np.isnan(y_long[20:32]).all()

    # ne modifie pas les points valides
    assert np.allclose(y_small[0:10], x[0:10], equal_nan=True)
    assert np.allclose(y_small[15:], x[15:], equal_nan=True)


def test_fill_gaps_spline_returns_input_if_not_enough_points():
    # trop peu de points valides pour spline cubique
    x = np.array([np.nan, 1.0, np.nan, np.nan], dtype=np.float32)
    y = fill_gaps_spline_1d(x, gap_max=10)
    assert np.isnan(y[0])
    assert y[1] == 1.0


def test_butter_lowpass_reduces_noise_on_valid_segment():
    fs = 240.0
    t = np.arange(0, 2.0, 1 / fs, dtype=np.float32)  # 2 secondes
    # signal "propre" + bruit HF
    clean = np.sin(2 * np.pi * 2.0 * t).astype(np.float32)  # 2 Hz
    noise = 0.2 * np.sin(2 * np.pi * 40.0 * t).astype(np.float32)  # 40 Hz
    x = clean + noise

    y = butter_lowpass_filtfilt_1d(x, fs=fs, cutoff_hz=6.0, order=2)

    # le filtre doit réduire la variance (pas forcément énorme mais notable)
    assert np.var(y) < np.var(x)

    # et garder la même taille
    assert y.shape == x.shape


def test_butter_lowpass_preserves_nans_and_filters_segments():
    fs = 240.0
    x = np.sin(np.linspace(0, 10, 200, dtype=np.float32))
    x[50:60] = np.nan  # gap

    y = butter_lowpass_filtfilt_1d(x, fs=fs, cutoff_hz=6.0, order=2)

    # NaNs doivent rester NaN
    assert np.isnan(y[50:60]).all()

    # segments valides doivent rester finis
    assert np.isfinite(y[:50]).all()
    assert np.isfinite(y[60:]).all()


def test_mask_low_visibility():
    arr = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    vis = np.array([0.9, 0.2, 0.5], dtype=np.float32)

    out = mask_low_visibility(arr, vis, thr=0.4)

    assert out[0] == 10.0
    assert np.isnan(out[1])  # Visibilité sous 0.4
    assert out[2] == 30.0


def test_clean_landmark_xy():
    # Création de données mockées : 20 frames, 33 landmarks, coordonnées X/Y (N, 33, 2)
    xy_px = np.ones((20, 33, 2), dtype=np.float32) * 100.0
    vis = np.ones((20, 33), dtype=np.float32)

    # On simule une perte de visibilité (gap) de 3 frames sur le landmark 16
    vis[5:8, 16] = 0.1

    config = {"fps": 30.0, "vis_thr": 0.3, "gap_max": 10, "cutoff_hz": 6.0, "order": 2}

    x_clean, y_clean, quality = clean_landmark_xy(xy_px, vis, idx=16, config=config)

    # Vérification des formes
    assert x_clean.shape == (20,)
    assert y_clean.shape == (20,)

    # Le trou de 3 frames aurait dû être géré par l'interpolation spline car 3 <= gap_max (10)
    assert not np.isnan(x_clean).any()

    # Vérification des métriques de qualité
    assert quality["max_gap_raw"] == 3
    assert quality["nan_ratio_raw"] == 3 / 20
    assert quality["nan_ratio_clean"] == 0.0


def test_clean_all_landmarks():
    # Mock data: 20 frames, 33 landmarks
    xy_px = np.ones((20, 33, 2), dtype=np.float32) * 100.0
    vis = np.ones((20, 33), dtype=np.float32)

    config = {"fps": 30.0, "vis_thr": 0.3, "gap_max": 10, "cutoff_hz": 6.0, "order": 2}

    indices = [RIGHT_WRIST, LEFT_HIP]

    result_dict = clean_all_landmarks(xy_px, vis, indices, config)

    # Vérification de la présence des clés
    assert "RIGHT_WRIST_x" in result_dict
    assert "RIGHT_WRIST_y" in result_dict
    assert "LEFT_HIP_x" in result_dict
    assert "LEFT_HIP_y" in result_dict

    # Vérification des dimensions
    assert result_dict["RIGHT_WRIST_x"].shape == (20,)
    assert result_dict["LEFT_HIP_y"].shape == (20,)


def test_manager_dod_short_segment_no_crash():
    """DoD: run valid court (ex: 10 points) -> ne crash pas."""
    from src.core.signal_proc import butter_lowpass_filtfilt_1d

    # Pour un ordre 2, max(len(a), len(b)) vaut 3. Donc padlen = 9.
    # Un tableau de 8 points ferait crasher filtfilt si non géré.
    x = np.ones(8, dtype=np.float32)
    x[4] = 2.0  # Petite variation

    # Ne doit PAS crasher
    y = butter_lowpass_filtfilt_1d(x, fs=30.0, cutoff_hz=6.0, order=2)

    # Doit renvoyer les données intactes
    assert np.allclose(y, x)
    assert np.isfinite(y).all()


def test_manager_dod_spline_exact_gap_and_over():
    """DoD: trou exact gap_max rempli, trou gap_max+1 non rempli."""
    from src.core.signal_proc import fill_gaps_spline_1d

    x = np.ones(20, dtype=np.float32)
    x[5:15] = np.nan  # Trou de 10 frames exact

    # Exact gap_max (10) -> Doit être comblé
    y_exact = fill_gaps_spline_1d(x.copy(), gap_max=10)
    assert not np.isnan(y_exact).any()

    # gap_max+1 (Si la tolérance n'est que de 9) -> Doit rester NaN
    y_over = fill_gaps_spline_1d(x.copy(), gap_max=9)
    assert np.isnan(y_over[5:15]).all()


def test_manager_dod_all_nans():
    """DoD: cas "tout NaN" -> retour stable (pas de crash)."""
    from src.core.signal_proc import butter_lowpass_filtfilt_1d, fill_gaps_spline_1d

    x = np.full(20, np.nan, dtype=np.float32)

    # La spline doit recracher du NaN tranquillement
    y = fill_gaps_spline_1d(x, gap_max=10)
    assert np.isnan(y).all()

    # Butterworth doit recracher du NaN tranquillement
    z = butter_lowpass_filtfilt_1d(x, fs=30.0, cutoff_hz=6.0, order=2)
    assert np.isnan(z).all()
