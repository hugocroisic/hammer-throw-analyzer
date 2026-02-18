import numpy as np
import pytest
from src.vision.pose_detector import PoseResult


def test_pose_result_empty_shapes_and_types():
    res = PoseResult.empty()
    assert res.ok is False
    assert isinstance(res.xy_px, np.ndarray)
    assert isinstance(res.vis, np.ndarray)
    assert res.xy_px.shape == (33, 2)
    assert res.vis.shape == (33,)
    assert res.xy_px.dtype == np.float32
    assert res.vis.dtype == np.float32
    # xy est NaN, vis est 0
    assert np.isnan(res.xy_px).all()
    assert np.all(res.vis == 0.0)


def test_pose_result_raises_on_wrong_shapes():
    with pytest.raises(ValueError):
        PoseResult(
            xy_px=np.zeros((32, 2), dtype=np.float32),
            vis=np.zeros((33,), dtype=np.float32),
            ok=True,
        )

    with pytest.raises(ValueError):
        PoseResult(
            xy_px=np.zeros((33, 2), dtype=np.float32),
            vis=np.zeros((32,), dtype=np.float32),
            ok=True,
        )
