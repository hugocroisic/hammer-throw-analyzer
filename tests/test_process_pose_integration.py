from pathlib import Path

import numpy as np
import pytest
from src.core import process_pose as process_pose_mod
from src.vision import extract_pose as extract_pose_mod

VIDEO_PATH = Path("data/raw_videos/input3.mp4")
MODEL_PATH = Path("data/models/pose_landmarker_lite.task")


def _ready_assets() -> bool:
    return VIDEO_PATH.exists() and MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000


@pytest.mark.integration
@pytest.mark.skipif(not _ready_assets(), reason="Missing video or model for integration test")
def test_process_pose_end_to_end(tmp_path, monkeypatch):
    out_npz = tmp_path / "pose_raw_test.npz"
    out_dir = tmp_path / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) run extract_pose.main() with patched argv
    monkeypatch.setattr(
        "sys.argv",
        [
            "extract_pose",
            "--video",
            str(VIDEO_PATH),
            "--out",
            str(out_npz),
            "--max-frames",
            "30",
            "--model",
            str(MODEL_PATH),
        ],
    )
    rc = extract_pose_mod.main()
    assert rc == 0
    assert out_npz.exists()

    d = np.load(str(out_npz), allow_pickle=True)
    assert d["xy_px"].ndim == 3 and d["xy_px"].shape[1:] == (33, 2)
    assert d["vis"].ndim == 2 and d["vis"].shape[1:] == (33,)

    # 2) run process_pose.main() with patched argv
    monkeypatch.setattr(
        "sys.argv",
        [
            "process_pose",
            "--in",
            str(out_npz),
            "--out-dir",
            str(out_dir),
            "--vis-thr",
            "0.3",
            "--gap-max",
            "10",
            "--cutoff-hz",
            "6.0",
            "--order",
            "2",
        ],
    )
    rc2 = process_pose_mod.main()
    assert rc2 == 0

    # 3) Vérification des nouveaux fichiers de l'Epic S2-C
    csv_path = out_dir / "analysis.csv"
    png_path = out_dir / "analysis.png"
    assert csv_path.exists()
    assert png_path.exists()

    # CSV has header + data rows
    a = np.genfromtxt(str(csv_path), delimiter=",", names=True)
    assert a.shape[0] > 0
    # check new required columns exist
    for col in ["t_s", "radius_px", "speed_px_s", "x_factor_deg"]:
        assert col in a.dtype.names
