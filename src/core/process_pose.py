import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from src.core.landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER, RIGHT_WRIST
from src.core.physics import calc_distance_1d, calc_speed_1d, calc_x_factor
from src.core.signal_proc import clean_all_landmarks
from src.utils.config_loader import load_preset


def build_argparser():
    p = argparse.ArgumentParser(prog="process_pose")
    p.add_argument("--in", dest="inp", required=True, help="Input pose_raw.npz")
    p.add_argument("--out-dir", default="data/exports", help="Output folder")
    p.add_argument(
        "--preset",
        type=str,
        choices=["fast", "robust"],
        default="fast",
        help="Choix du preset de filtrage YAML",
    )
    p.add_argument(
        "--config", type=str, default="config/settings.yaml", help="Chemin vers le fichier YAML"
    )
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

    # 1) Configuration via YAML
    config = load_preset(args.config, args.preset)
    config["fps"] = fps  # On injecte le FPS dynamiquement

    print(f"[process_pose] Utilisation du preset '{args.preset}' : {config}")

    # Les points vitaux
    target_indices = [RIGHT_WRIST, RIGHT_SHOULDER, LEFT_SHOULDER, RIGHT_HIP, LEFT_HIP]

    # 2) Nettoyage global multi-points
    cleaned_signals = clean_all_landmarks(xy_px, vis, target_indices, config)

    # 3) Calculs biomécaniques (Extraction des variables raccourcies pour la lisibilité)
    w_x, w_y = cleaned_signals["RIGHT_WRIST_x"], cleaned_signals["RIGHT_WRIST_y"]
    sr_x, sr_y = cleaned_signals["RIGHT_SHOULDER_x"], cleaned_signals["RIGHT_SHOULDER_y"]
    sl_x, sl_y = cleaned_signals["LEFT_SHOULDER_x"], cleaned_signals["LEFT_SHOULDER_y"]
    hr_x, hr_y = cleaned_signals["RIGHT_HIP_x"], cleaned_signals["RIGHT_HIP_y"]
    hl_x, hl_y = cleaned_signals["LEFT_HIP_x"], cleaned_signals["LEFT_HIP_y"]

    radius_px = calc_distance_1d(sr_x, sr_y, w_x, w_y)
    speed_px_s = calc_speed_1d(w_x, w_y, t)
    x_factor_deg = calc_x_factor(sl_x, sl_y, sr_x, sr_y, hl_x, hl_y, hr_x, hr_y)

    # 4) Préparation des métadonnées du contrat de données
    SCHEMA_VERSION = "1.0"
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source": str(in_path),
        "preset": args.preset,
        "params": config,
    }

    # 5) Sauvegarde du NPZ global avec métadonnées et résultats biomécaniques
    npz_path = out_dir / "signals_clean.npz"
    np.savez_compressed(
        str(npz_path),
        t=t,
        fps=np.float32(fps),
        metadata=metadata,
        radius_px=radius_px,
        speed_px_s=speed_px_s,
        x_factor_deg=x_factor_deg,
        **cleaned_signals,
    )

    print(f"[process_pose] wrote {npz_path} (Schema v{SCHEMA_VERSION})")

    # 6) Export CSV (analysis.csv)
    csv_path = out_dir / "analysis.csv"
    header = "t_s,radius_px,speed_px_s,x_factor_deg"
    mat = np.column_stack([t, radius_px, speed_px_s, x_factor_deg]).astype(np.float32)
    np.savetxt(str(csv_path), mat, delimiter=",", header=header, comments="")

    # 7) Export PNG multi-courbes (analysis.png)
    png_path = out_dir / "analysis.png"
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axs[0].plot(t, radius_px, label="Rayon Proxy (px)", color="#1f77b4", linewidth=2)
    axs[0].set_ylabel("Pixels")
    axs[0].legend(loc="upper left")
    axs[0].grid(True, linestyle="--", alpha=0.6)

    axs[1].plot(t, speed_px_s, label="Vitesse Poignet (px/s)", color="#ff7f0e", linewidth=2)
    axs[1].set_ylabel("px / s")
    axs[1].legend(loc="upper left")
    axs[1].grid(True, linestyle="--", alpha=0.6)

    axs[2].plot(t, x_factor_deg, label="X-Factor Proxy (°)", color="#2ca02c", linewidth=2)
    axs[2].set_ylabel("Degrés")
    axs[2].set_xlabel("Temps (s)")
    axs[2].legend(loc="upper left")
    axs[2].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(str(png_path), dpi=150)
    plt.close()

    print(f"[process_pose] wrote {csv_path}")
    print(f"[process_pose] wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
