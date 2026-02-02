import cv2
import numpy as np
import torch
import traceback
from typing import List
from PIL import Image

# --- CONFIG ---
ENABLE_HAAR_FALLBACK = True

# Global Import Check
try:
    from facenet_pytorch import MTCNN
    GLOBAL_HAS_MTCNN = True
except ImportError:
    print("⚠️ MTCNN not installed.")
    GLOBAL_HAS_MTCNN = False

from app.config import settings
from app_logging.event_logger import log_event


class FaceDetector:
    def __init__(self):
        self.haar_detector = None
        self.use_mtcnn = GLOBAL_HAS_MTCNN
        self.mtcnn = None
        
        # 1. Initialize MTCNN
        if self.use_mtcnn:
            print("✅ Loading MTCNN (PyTorch)...")
            try:
                # --- FIX: FORCE CPU FOR MTCNN ---
                # The Apple MPS (GPU) has a bug with AdaptiveAvgPool2d used in MTCNN.
                # We force CPU to avoid the "input sizes must be divisible" crash.
                device = 'cpu' 
                
                self.mtcnn = MTCNN(
                    keep_all=True,
                    min_face_size=20,
                    thresholds=[0.5, 0.6, 0.6], 
                    factor=0.709,
                    device=device
                )
                print(f"✅ MTCNN Loaded on {device} (Stability Mode)")
            except Exception as e:
                print(f"❌ MTCNN Init Failed: {e}")
                self.use_mtcnn = False
        
        # 2. Initialize Haar (Always load as backup)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar_detector = cv2.CascadeClassifier(cascade_path)

    def detect(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        # Try MTCNN first
        if self.use_mtcnn and self.mtcnn is not None:
            faces = self._detect_mtcnn(frames)
            if len(faces) > 0:
                return faces
            
            print("⚠️ MTCNN found 0 faces. Switching to Haar Backup...")

        # Fallback to Haar if MTCNN failed or found nothing
        if ENABLE_HAAR_FALLBACK:
            return self._detect_haar_rotational(frames)
        
        return []

    def _detect_mtcnn(self, frames):
        face_crops = []
        total_faces = 0
        
        for i, frame in enumerate(frames):
            if frame is None or frame.size == 0: continue

            # Rotations to try
            orientations = [
                (frame, "original"),
                (cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE), "rot90"),
                (cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE), "rot270")
            ]

            detected_in_frame = False
            for (curr_frame, label) in orientations:
                if detected_in_frame: break

                try:
                    # Convert to PIL RGB
                    if curr_frame.shape[2] == 3:
                        rgb = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2RGB)
                    else:
                        rgb = curr_frame
                    
                    pil_img = Image.fromarray(rgb)
                    
                    # RUN MTCNN
                    boxes, _ = self.mtcnn.detect(pil_img)
                    
                    if boxes is not None and len(boxes) > 0:
                        detected_in_frame = True
                        h, w, _ = curr_frame.shape
                        
                        for box in boxes:
                            face_crops.append(self._crop_face(curr_frame, box, is_xyxy=True))
                            total_faces += 1
                
                except Exception as e:
                    # We still print errors, but on CPU they should disappear
                    print(f"❌ MTCNN Error on frame {i} ({label}): {e}")
                    continue

        log_event("FACES_DETECTED_MTCNN", {"count": total_faces})
        return face_crops

    def _detect_haar_rotational(self, frames):
        """
        Dumb but reliable backup.
        """
        face_crops = []
        total_faces = 0
        
        print("🔄 Running Haar Fallback (Rotational)...")

        for frame in frames:
            # Try 3 orientations
            found = False
            
            # 1. Normal
            faces = self._run_haar(frame)
            if len(faces) > 0:
                frame_ref = frame
                found = True
            
            # 2. Rot 90
            if not found:
                frame_90 = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                faces = self._run_haar(frame_90)
                if len(faces) > 0:
                    frame_ref = frame_90
                    found = True
            
            # 3. Rot 270
            if not found:
                frame_270 = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                faces = self._run_haar(frame_270)
                if len(faces) > 0:
                    frame_ref = frame_270
                    found = True
            
            # Process results
            for (x, y, w, h) in faces:
                # Haar returns xywh, convert to xyxy box
                box = [x, y, x+w, y+h] 
                face_crops.append(self._crop_face(frame_ref, box, is_xyxy=True))
                total_faces += 1

        log_event("FACES_DETECTED_HAAR", {"count": total_faces})
        return face_crops

    def _run_haar(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return self.haar_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
        )

    def _crop_face(self, frame, box, is_xyxy=True):
        h_img, w_img, _ = frame.shape
        
        if is_xyxy:
            x1, y1, x2, y2 = [int(b) for b in box]
            w = x2 - x1
            h = y2 - y1
        else:
            x1, y1, w, h = [int(b) for b in box]
        
        # 40% Margin
        margin_x = int(w * 0.4)
        margin_y = int(h * 0.4)
        
        nx1 = max(0, x1 - margin_x)
        ny1 = max(0, y1 - margin_y)
        nx2 = min(w_img, x1 + w + margin_x)
        ny2 = min(h_img, y1 + h + margin_y)
        
        face = frame[ny1:ny2, nx1:nx2]
        
        try:
            return cv2.resize(face, (settings.FACE_IMAGE_SIZE, settings.FACE_IMAGE_SIZE))
        except:
            return np.zeros((settings.FACE_IMAGE_SIZE, settings.FACE_IMAGE_SIZE, 3), dtype=np.uint8)

def detect_faces(frames: List[np.ndarray]) -> List[np.ndarray]:
    detector = FaceDetector()
    return detector.detect(frames)