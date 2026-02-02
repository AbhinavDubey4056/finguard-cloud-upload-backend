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
    min_val = face_tensor.min().item()
    max_val = face_tensor.max().item()
    print(f"📊 DATA CHECK: Min={min_val:.2f} | Max={max_val:.2f} (Should be -1 to 1)")

    with torch.no_grad():
        # =========================================================
        # START OF CHANGES (Test Time Augmentation)
        # =========================================================
        
        # 1. First Pass (Normal)
        outputs1 = model(face_tensor)
        probs1 = torch.softmax(outputs1, dim=1)
        fake_score1 = probs1[:, 0] # Assuming Index 0 is Fake class

        # 2. Second Pass (Flipped / Mirrored)
        # We flip the tensor along dimension 3 (Width)
        face_tensor_flipped = torch.flip(face_tensor, [3]) 
        outputs2 = model(face_tensor_flipped)
        probs2 = torch.softmax(outputs2, dim=1)
        fake_score2 = probs2[:, 0]

        # 3. Average the scores
        # This reduces random errors. If the model is confident, both will be high.
        # If it's a glitch, one might be low, averaging it out.
        final_fake_probs = (fake_score1 + fake_score2) / 2.0

        # Debug Print (Using the averaged score)
        print(f"🔍 PREDICTION (TTA): Fake(0): {final_fake_probs[0]:.4f}")

        # =========================================================
        # END OF CHANGES
        # =========================================================

    predictions = final_fake_probs.detach().cpu().numpy().tolist()
    return predictions