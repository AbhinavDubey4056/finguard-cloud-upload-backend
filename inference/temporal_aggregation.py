import numpy as np
from typing import List

from app_logging.event_logger import log_event


def aggregate_predictions(predictions: List[float]) -> float:
    """
    Aggregates per-face / per-frame predictions into a single video-level score.

    Strategy (UPDATED FOR SECURITY):
    - We use the 90th Percentile instead of the Median.
    - This creates a "Guilty until proven innocent" bias.
    - If even a small section of the video (10%) looks highly fake, 
      the whole video gets a high score.

    Args:
        predictions: List of deepfake probabilities [0,1]

    Returns:
        float: aggregated deepfake confidence score
    """

    if not predictions:
        return 0.0

    scores = np.array(predictions, dtype=np.float32)

    # Clip for numerical safety
    scores = np.clip(scores, 0.0, 1.0)

    # --- REMOVED OUTLIER FILTERING ---
    # We DO NOT want to remove the top 5% of scores anymore. 
    # Those "outliers" are often the exact moment the deepfake glitches.
    
    # --- NEW: AGGRESSIVE AGGREGATION ---
    # Use 90th percentile. 
    # Example: If 90% of frames are 0.1 (Real) but 10% are 0.9 (Fake), 
    # Median would give ~0.1. Percentile(90) gives ~0.9.
    final_score = float(np.percentile(scores, 90))

    log_event(
        "TEMPORAL_AGGREGATION_COMPLETE",
        {
            "raw_count": len(scores),
            "strategy": "90th_percentile",
            "final_score": final_score
        }
    )

    return final_score
