import numpy as np
from src.core.signal_proc import butter_lowpass_filtfilt_1d, fill_gaps_spline_1d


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
