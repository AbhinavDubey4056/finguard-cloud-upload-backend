import torch
import numpy as np
from typing import List
from torchvision import transforms
from PIL import Image

from inference.model_loader import get_model_loader
from app.config import settings
from app_logging.event_logger import log_event


def run_inference(faces: List[np.ndarray]) -> List[float]:
    if len(faces) == 0:
        return []

    loader = get_model_loader()
    model = loader.get_model()
    device = loader.get_device()

    # Preprocessing
    preprocess = transforms.Compose([
        transforms.Resize((299, 299)), 
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    processed_faces = []
    for face in faces:
        if face.dtype != np.uint8:
             face = (face * 255).astype(np.uint8)
        pil_img = Image.fromarray(face)
        tensor_img = preprocess(pil_img)
        processed_faces.append(tensor_img)

    face_tensor = torch.stack(processed_faces).to(device)
    if settings.USE_FP16:
        face_tensor = face_tensor.half()

    # --- SANITY CHECK ---
    # Look at your terminal! 
    # Max should be around 1.0, Min around -1.0. 
    # If Max is 255, normalization is broken.
    min_val = face_tensor.min().item()
    max_val = face_tensor.max().item()
    print(f"📊 DATA CHECK: Min={min_val:.2f} | Max={max_val:.2f} (Should be -1 to 1)")

    with torch.no_grad():
        outputs = model(face_tensor)
        probs = torch.softmax(outputs, dim=1)
        
        # Print Raw Probs for debugging
        print(f"🔍 PREDICTION: Fake(0): {probs[0][0]:.4f} | Real(1): {probs[0][1]:.4f}")

        # GRAB INDEX 0 (FAKE)
        fake_probs = probs[:, 0] 

    predictions = fake_probs.detach().cpu().numpy().tolist()
    return predictions