from pathlib import Path

import cv2
import numpy as np
import pytest
from src.core.landmarks import BLAZEPOSE_NAMES
from src.vision.pose_detector import PoseDetector

MODEL_PATH = Path("data/models/pose_landmarker_lite.task")
IMG_PATH = Path("data/raw_videos/bigot.jpg")


def _model_ready() -> bool:
    return MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000  # > 1MB


@pytest.mark.skipif(not _model_ready(), reason="Pose model (.task) missing or too small")
def test_pose_detector_infer_smoke():
    assert IMG_PATH.exists(), "Image de test manquante: data/raw_videos/bigot.jpg"

    detector = PoseDetector(model_path=str(MODEL_PATH))

    assert len(detector.kp_names) == 33
    assert detector.kp_names == BLAZEPOSE_NAMES

    img = cv2.imread(str(IMG_PATH))
    assert img is not None, "cv2.imread a échoué (chemin/format image?)"

    res = detector.infer(img, timestamp_ms=0)

    # On vérifie surtout: pas d'exception + contrat respecté
    assert isinstance(res.ok, bool)
    assert res.xy_px.shape == (33, 2)
    assert res.vis.shape == (33,)
    assert res.xy_px.dtype == np.float32
    assert res.vis.dtype == np.float32

    # vis doit rester dans [0,1] (tolérance légère)
    assert float(np.nanmin(res.vis)) >= -1e-6
    assert float(np.nanmax(res.vis)) <= 1.0 + 1e-6

    # Si ok=True, xy doit être fini (pas NaN partout)
    if res.ok:
        assert not np.isnan(res.xy_px).all()
