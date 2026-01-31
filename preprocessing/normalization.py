import cv2
import numpy as np

from app.config import settings
from app_logging.event_logger import log_event


def normalize_frames(frames):
    """
    Prepares raw video frames for face detection.
    
    CRITICAL FIX: 
    - We do NOT resize the full frame to FACE_IMAGE_SIZE (299). 
      We need high-res frames so the face detector can find details.
    - We do NOT divide by 255 here. We keep it as uint8 (0-255).
    """

    normalized_frames = []

    for frame in frames:
        # 1. Convert BGR (OpenCV default) → RGB
        # We perform NO resizing here. We want full resolution.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 2. Ensure standard uint8 format (0-255)
        # This prevents the type mismatch errors we saw earlier
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).astype(np.uint8)

        normalized_frames.append(rgb)

    log_event(
        "FRAMES_NORMALIZED",
        {
            "frame_count": len(normalized_frames),
            "note": "Kept original resolution for detection"
        }
    )

    return normalized_frames