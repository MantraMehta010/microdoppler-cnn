"""
predict.py
==========
Run inference on a single spectrogram image (real-time prediction step
from the Technical Approach slide: "Prediction on real data using model").

Usage:
    python predict.py --image path/to/spectrogram.jpg --checkpoint models/checkpoints/best_model.pth
"""

import os
import sys
import argparse

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from models.cnn_model import MicroDopplerCNN
from utils.dataset import get_eval_transform, IDX_TO_CLASS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image",      type=str, required=True, help="Path to spectrogram image")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint")
    p.add_argument("--img_size",   type=int, default=128)
    return p.parse_args()


@torch.no_grad()
def predict(image_path: str, checkpoint_path: str, img_size: int = 128) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = MicroDopplerCNN(num_classes=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    # Load + preprocess image
    transform = get_eval_transform(img_size)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)   # add batch dim

    # Inference
    probs = model.predict_proba(tensor).squeeze(0).cpu()
    pred_idx = int(probs.argmax())

    return {
        "prediction":   IDX_TO_CLASS[pred_idx].upper(),
        "bird_prob":    float(probs[0]),
        "drone_prob":   float(probs[1]),
        "confidence":   float(probs[pred_idx]),
    }


def main():
    args = parse_args()

    if not os.path.exists(args.image):
        print(f"ERROR: Image not found: {args.image}")
        sys.exit(1)
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    result = predict(args.image, args.checkpoint, args.img_size)

    print("\n" + "=" * 40)
    print("  MICRO-DOPPLER TARGET CLASSIFICATION")
    print("=" * 40)
    print(f"  Image       : {args.image}")
    print(f"  Prediction  : {result['prediction']}")
    print(f"  Drone Prob  : {result['drone_prob']:.4f}")
    print(f"  Bird  Prob  : {result['bird_prob']:.4f}")
    print(f"  Confidence  : {result['confidence']:.4f}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    main()
