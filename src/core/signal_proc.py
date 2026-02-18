import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt


def mask_low_visibility(xy: np.ndarray, vis: np.ndarray, thr: float) -> np.ndarray:
    return np.ndarray(np.nan, np.nan) if vis < thr else xy


def fill_gaps_spline_1d(x: np.ndarray, gap_max: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n == 0:
        return x
    valid = ~np.isnan(x)
    if valid.sum() < 4:
        # pas assez de points pour une spline cubique
        return x

    t = np.arange(n, dtype=np.float32)
    cs = CubicSpline(t[valid], x[valid], bc_type="natural")
    x_interp = cs(t).astype(np.float32)

    out = x.copy()

    # repérer les runs de NaN
    nan_idx = np.where(~valid)[0]
    if nan_idx.size == 0:
        return out

    # grouper par runs contigus
    start = nan_idx[0]
    prev = nan_idx[0]
    for idx in nan_idx[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            run_len = prev - start + 1
            if run_len <= gap_max:
                out[start : prev + 1] = x_interp[start : prev + 1]
            start = idx
            prev = idx

    # dernier run
    run_len = prev - start + 1
    if run_len <= gap_max:
        out[start : prev + 1] = x_interp[start : prev + 1]

    return out


def butter_lowpass_filtfilt_1d(
    x: np.ndarray, fs: float, cutoff_hz: float, order: int
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n == 0:
        return x

    valid = ~np.isnan(x)
    if valid.sum() == 0:
        return x

    # design filter
    nyq = 0.5 * fs
    wn = cutoff_hz / nyq
    wn = min(max(wn, 1e-6), 0.999999)  # clamp
    b, a = butter(order, wn, btype="low")

    out = x.copy()

    # segments continus valides
    idxs = np.where(valid)[0]
    seg_start = idxs[0]
    prev = idxs[0]
    for idx in idxs[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            _filter_segment(out, seg_start, prev, b, a)
            seg_start = idx
            prev = idx
    _filter_segment(out, seg_start, prev, b, a)

    return out


def _filter_segment(arr: np.ndarray, i0: int, i1: int, b, a) -> None:
    seg = arr[i0 : i1 + 1]
    # filtfilt nécessite une longueur minimale (dépend de l'ordre)
    if seg.size < 3 * (max(len(a), len(b))):
        return
    arr[i0 : i1 + 1] = filtfilt(b, a, seg).astype(np.float32)
