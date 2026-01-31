import cv2
import numpy as np
from typing import List

from app.config import settings
from app_logging.event_logger import log_event


class FaceDetector:
    def __init__(self):
        # Using Haar Cascade
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)

        if self.detector.empty():
            raise RuntimeError("Failed to load face detection model")

    def detect(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """
        Detects faces with a 40% MARGIN to capture deepfake artifacts (jawline/forehead).
        """

        face_crops = []
        total_faces = 0

        for frame in frames:
            # 1. Ensure input is uint8
            if frame.dtype != np.uint8:
                frame_uint8 = (frame * 255).astype(np.uint8)
            else:
                frame_uint8 = frame

            gray = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2GRAY)

            faces = self.detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(64, 64)
            )

            for (x, y, w, h) in faces:
                # --- NEW: ADD PADDING (MARGIN) ---
                # Deepfake artifacts are usually on the edges (chin, forehead).
                # We expand the box by 40% to catch them.
                margin_x = int(w * 0.4)
                margin_y = int(h * 0.4)

                x1 = max(0, x - margin_x)
                y1 = max(0, y - margin_y)
                x2 = min(frame_uint8.shape[1], x + w + margin_x)
                y2 = min(frame_uint8.shape[0], y + h + margin_y)

                # Crop the expanded region
                face = frame_uint8[y1:y2, x1:x2]

                # Resize to model input size (299)
                try:
                    face_resized = cv2.resize(
                        face,
                        (settings.FACE_IMAGE_SIZE, settings.FACE_IMAGE_SIZE),
                        interpolation=cv2.INTER_LINEAR
                    )
                    face_crops.append(face_resized)
                    total_faces += 1
                except Exception:
                    continue # Skip empty crops

        log_event(
            "FACES_DETECTED",
            {
                "frames_processed": len(frames),
                "faces_detected": total_faces,
                "note": "Applied 40% margin"
            }
        )

        return face_crops


def detect_faces(frames: List[np.ndarray]) -> List[np.ndarray]:
    detector = FaceDetector()
    return detector.detect(frames)