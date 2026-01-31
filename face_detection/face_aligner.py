import numpy as np
from typing import List
from app_logging.event_logger import log_event

class FaceAligner:
    """
    DISABLED ALIGNER.
    Passes faces through directly to match the 'Resize-Only' training pipeline.
    """

    def __init__(self):
        pass # No models needed

    def align_faces(self, faces: List[np.ndarray]) -> List[np.ndarray]:
        """
        Simply returns the faces as-is.
        """
        # We perform NO rotation. We just pass the data along.
        # This matches your training script which used simple Resizing.
        
        log_event(
            "FACES_ALIGNED",
            {
                "faces_input": len(faces),
                "faces_aligned": len(faces),
                "note": "Alignment skipped to match training"
            }
        )

        return faces

# Functional wrapper
def align_faces(faces: List[np.ndarray]) -> List[np.ndarray]:
    aligner = FaceAligner()
    return aligner.align_faces(faces)