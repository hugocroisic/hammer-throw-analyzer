import cv2


class VideoStream:
    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Impossible d'ouvrir la vidéo: {path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps_video = float(self.cap.get(cv2.CAP_PROP_FPS))

        self.frame_idx = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return False, None, self.frame_idx

        idx = self.frame_idx
        self.frame_idx += 1
        return True, frame, idx

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
