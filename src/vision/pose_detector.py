from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from src.core.landmarks import BLAZEPOSE_NAMES


@dataclass
class PoseResult:
    xy_px: np.ndarray
    vis: np.ndarray
    ok: bool

    def __post_init__(self):
        if self.xy_px.shape != (33, 2):
            raise ValueError(f"xy_px attendu (33,2), reçu {self.xy_px.shape}")
        if self.vis.shape != (33,):
            raise ValueError(f"vis attendu (33,), reçu {self.vis.shape}")

    @staticmethod
    def empty() -> "PoseResult":
        xy = np.full((33, 2), np.nan, dtype=np.float32)
        vis = np.zeros((33,), dtype=np.float32)
        return PoseResult(xy_px=xy, vis=vis, ok=False)


class PoseDetector:
    def __init__(
        self,
        model_path: str,
        num_poses: int = 1,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = PoseLandmarker.create_from_options(options)

        self.kp_names = BLAZEPOSE_NAMES

    def infer(self, frame_bgr, timestamp_ms: int) -> PoseResult:
        if frame_bgr is None or frame_bgr.size == 0:
            return PoseResult.empty()

        H, W = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self.landmarker.detect_for_video(image, timestamp_ms)

        if result.pose_landmarks is None or len(result.pose_landmarks) == 0:
            return PoseResult.empty()

        xy = np.empty((33, 2), dtype=np.float32)
        vis = np.empty((33,), dtype=np.float32)

        pose0 = result.pose_landmarks[0]

        for i in range(33):
            lm = pose0[i]
            xy[i] = (lm.x * W, lm.y * H)

            if hasattr(lm, "visibility"):
                vis[i] = lm.visibility
            else:
                vis[i] = 1.0

        return PoseResult(xy_px=xy, vis=vis, ok=True)

    def close(self):
        self.landmarker.close()
