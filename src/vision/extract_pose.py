import argparse
from pathlib import Path

import numpy as np

from .pose_detector import PoseDetector
from .video_stream import VideoStream


def build_argparser():
    p = argparse.ArgumentParser(
        prog="extract_pose", description="Extract MediaPipe Pose to pose_raw.npz"
    )
    p.add_argument("--video", required=True, type=str, help="Path to input video (.mp4, .mov, ...)")
    p.add_argument("--out", required=True, type=str, help="Path to output .npz (pose_raw.npz)")
    p.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Override FPS (e.g. 240). If omitted, use video FPS.",
    )
    p.add_argument(
        "--max-frames", type=int, default=None, help="Optional limit for quick tests (e.g. 300)."
    )
    p.add_argument(
        "--model",
        type=str,
        default="data/models/pose_landmarker_lite.task",
        help="Path to MediaPipe PoseLandmarker .task model",
    )
    return p


def main():
    args = build_argparser().parse_args()

    video_path = Path(args.video)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stream = VideoStream(str(video_path))
    detector = PoseDetector(model_path=str(Path(args.model)))

    fps_video = stream.fps_video
    fps_used = float(args.fps) if args.fps is not None else float(fps_video)

    print(f"[extract_pose] video={video_path}")
    print(f"[extract_pose] fps_video={fps_video:.3f} fps_used={fps_used:.3f}")
    print(f"[extract_pose] size={stream.width}x{stream.height}")

    xy_list = []
    vis_list = []
    frame_idx_list = []

    n = 0
    try:
        while True:
            ok, frame_bgr, idx = stream.read()
            if not ok:
                break

            timestamp_ms = int(1000 * idx / fps_used)
            res = detector.infer(frame_bgr, timestamp_ms=timestamp_ms)

            xy_list.append(res.xy_px)
            vis_list.append(res.vis)
            frame_idx_list.append(idx)

            n += 1
            if args.max_frames is not None and n >= args.max_frames:
                break

            if n % 100 == 0:
                print(f"[extract_pose] processed {n} frames...")

    finally:
        stream.release()

    if n == 0:
        raise RuntimeError("Aucune frame traitée (vidéo vide ou non lisible).")

    xy_px = np.stack(xy_list).astype(np.float32)  # (N,33,2)
    vis = np.stack(vis_list).astype(np.float32)  # (N,33)
    frame_idx = np.array(frame_idx_list, dtype=np.int32)
    t = frame_idx.astype(np.float32) / fps_used  # (N,)

    kp_names = np.array(detector.kp_names, dtype=object)

    np.savez_compressed(
        str(out_path),
        fps=np.float32(fps_used),
        width=np.int32(stream.width),
        height=np.int32(stream.height),
        t=t,
        kp_names=kp_names,
        xy_px=xy_px,
        vis=vis,
        frame_idx=frame_idx,
        meta=np.array({"source": str(video_path)}, dtype=object),
    )

    print(f"[extract_pose] saved: {out_path} (N={n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
