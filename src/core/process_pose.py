import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from src.core.landmarks import RIGHT_WRIST
from src.core.signal_proc import butter_lowpass_filtfilt_1d, fill_gaps_spline_1d


def build_argparser():
    p = argparse.ArgumentParser(prog="process_pose")
    p.add_argument("--in", dest="inp", required=True, help="Input pose_raw.npz")
    p.add_argument("--out-dir", default="data/exports", help="Output folder")
    p.add_argument(
        "--wrist-idx", type=int, default=RIGHT_WRIST, help="Landmark index for right wrist"
    )
    p.add_argument("--vis-thr", type=float, default=0.3, help="Visibility threshold")
    p.add_argument("--gap-max", type=int, default=10, help="Max gap (frames) filled by spline")
    p.add_argument("--cutoff-hz", type=float, default=6.0, help="Butterworth cutoff (Hz)")
    p.add_argument("--order", type=int, default=2, help="Butterworth order")
    return p


def main():
    args = build_argparser().parse_args()

    in_path = Path(args.inp)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(str(in_path), allow_pickle=True)
    t = d["t"].astype(np.float32)  # (N,)
    fps = float(d["fps"])
    xy_px = d["xy_px"].astype(np.float32)  # (N,33,2)
    vis = d["vis"].astype(np.float32)  # (N,33)

    k = args.wrist_idx

    x_raw = xy_px[:, k, 0].copy()
    y_raw = xy_px[:, k, 1].copy()
    v_raw = vis[:, k].copy()

    # 1) mask low visibility
    mask_bad = v_raw < args.vis_thr
    x_raw[mask_bad] = np.nan
    y_raw[mask_bad] = np.nan

    nan_ratio = float(np.isnan(x_raw).mean())
    # max gap (frames)
    g = np.isnan(x_raw)
    max_gap = 0
    cur = 0
    for v in g:
        cur = cur + 1 if v else 0
        max_gap = max(max_gap, cur)

    print(
        "[process_pose] quality: "
        f"nan_raw={nan_ratio:.3f}, "
        f"max_gap_raw={max_gap} frames "
        f"(gap_max={args.gap_max})"
    )

    if max_gap > args.gap_max:
        print(
            "[process_pose] WARNING: long occlusions > gap_max => "
            "discontinuities may remain in raw."
        )

    # 2) fill small gaps (spline)
    x_fill = fill_gaps_spline_1d(x_raw, gap_max=args.gap_max)
    y_fill = fill_gaps_spline_1d(y_raw, gap_max=args.gap_max)

    # 3) butterworth (fs = fps_used)
    x_clean = butter_lowpass_filtfilt_1d(x_fill, fs=fps, cutoff_hz=args.cutoff_hz, order=args.order)
    y_clean = butter_lowpass_filtfilt_1d(y_fill, fs=fps, cutoff_hz=args.cutoff_hz, order=args.order)

    # 4) vitesse (px/s) via dérivée numérique
    dt = np.mean(np.diff(t)) if t.size > 1 else 1.0 / fps
    vx = np.gradient(x_clean, dt)
    vy = np.gradient(y_clean, dt)
    speed = np.sqrt(vx * vx + vy * vy).astype(np.float32)

    # 5) export CSV
    csv_path = out_dir / "wrist_series.csv"
    header = "t_s,x_raw_px,y_raw_px,x_clean_px,y_clean_px,speed_px_s,vis"
    mat = np.column_stack([t, x_raw, y_raw, x_clean, y_clean, speed, v_raw]).astype(np.float32)
    np.savetxt(str(csv_path), mat, delimiter=",", header=header, comments="")

    # 6) export PNG
    png_path = out_dir / "wrist_clean.png"
    plt.figure()
    plt.plot(t, x_raw, label="x_raw")
    plt.plot(t, x_clean, label="x_clean")
    plt.plot(t, y_raw, label="y_raw")
    plt.plot(t, y_clean, label="y_clean")
    plt.plot(t, speed, label="speed_px_s")
    plt.xlabel("t (s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(png_path), dpi=150)
    plt.close()

    print(f"[process_pose] wrote {csv_path}")
    print(f"[process_pose] wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
