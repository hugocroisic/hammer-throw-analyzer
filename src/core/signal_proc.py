import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt
from src.core.landmarks import BLAZEPOSE_NAMES


def mask_low_visibility(xy: np.ndarray, vis: np.ndarray, thr: float) -> np.ndarray:
    out = xy.copy()
    out[vis < thr] = np.nan
    return out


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
    """Filtre un segment de données valide. Ne fait rien si le segment est trop court."""
    seg = arr[i0 : i1 + 1]

    # filtfilt nécessite une longueur minimale strictement supérieure au padlen
    # padlen par défaut dans scipy = 3 * max(len(a), len(b))
    padlen = 3 * max(len(a), len(b))

    if seg.size <= padlen:
        # DoD Manager : "si segment < padlen -> no filter, pas de crash"
        # On laisse les données telles quelles (brutes ou splinées)
        return

    arr[i0 : i1 + 1] = filtfilt(b, a, seg).astype(np.float32)


def clean_landmark_xy(
    xy_px: np.ndarray, vis: np.ndarray, idx: int, config: dict
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Extrait et nettoie (masque + spline + butterworth) la série temporelle d'un landmark.

    Args:
        xy_px: Tableau numpy (N, 33, 2) des coordonnées.
        vis: Tableau numpy (N, 33) des visibilités.
        idx: L'index du landmark (ex: RIGHT_WRIST = 16).
        config: Dictionnaire contenant les paramètres (fps, vis_thr, gap_max, cutoff_hz, order).

    Returns
    -------
        x_clean, y_clean, quality_metrics
    """
    x_raw = xy_px[:, idx, 0].copy()
    y_raw = xy_px[:, idx, 1].copy()
    v_raw = vis[:, idx].copy()

    # Paramètres depuis la config
    fps = config.get("fps", 30.0)
    vis_thr = config.get("vis_thr", 0.3)
    gap_max = config.get("gap_max", 10)
    cutoff_hz = config.get("cutoff_hz", 6.0)
    order = config.get("order", 2)

    # 1. Masquage (Visibility threshold)
    x_raw = mask_low_visibility(x_raw, v_raw, vis_thr)
    y_raw = mask_low_visibility(y_raw, v_raw, vis_thr)

    # Calcul de la qualité brute
    nan_ratio_raw = float(np.isnan(x_raw).mean())

    is_nan = np.isnan(x_raw)
    max_gap_raw = 0
    cur_gap = 0
    for val in is_nan:
        if val:
            cur_gap += 1
            max_gap_raw = max(max_gap_raw, cur_gap)
        else:
            cur_gap = 0

    # 2. Interpolation des petits trous
    x_fill = fill_gaps_spline_1d(x_raw, gap_max=gap_max)
    y_fill = fill_gaps_spline_1d(y_raw, gap_max=gap_max)

    # 3. Filtrage passe-bas (Butterworth)
    x_clean = butter_lowpass_filtfilt_1d(x_fill, fs=fps, cutoff_hz=cutoff_hz, order=order)
    y_clean = butter_lowpass_filtfilt_1d(y_fill, fs=fps, cutoff_hz=cutoff_hz, order=order)

    # Qualité finale
    nan_ratio_clean = float(np.isnan(x_clean).mean())

    quality = {
        "nan_ratio_raw": nan_ratio_raw,
        "max_gap_raw": max_gap_raw,
        "nan_ratio_clean": nan_ratio_clean,
    }

    return x_clean, y_clean, quality


def clean_all_landmarks(
    xy_px: np.ndarray, vis: np.ndarray, indices: list[int], config: dict
) -> dict[str, np.ndarray]:
    """Nettoie une liste de landmarks et retourne un dictionnaire plat.

    Prêt à être sauvegardé dans un fichier .npz.
    """
    out_dict = {}
    for idx in indices:
        name = BLAZEPOSE_NAMES[idx]
        x_clean, y_clean, quality = clean_landmark_xy(xy_px, vis, idx, config)

        # On stocke les tableaux nettoyés avec des clés claires
        out_dict[f"{name}_x"] = x_clean
        out_dict[f"{name}_y"] = y_clean

    return out_dict
