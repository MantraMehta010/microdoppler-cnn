"""
models/cnn_model.py
===================
Micro-Doppler Spectrogram CNN for Drone vs Bird Classification
Team: ASTRODRONES_BITS | SIH2024 | Problem SIH1606
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MicroDopplerCNN(nn.Module):
    """
    CNN architecture for classifying micro-Doppler spectrograms.
    
    Pipeline (from feasibility slide):
      Input (3×H×W spectrogram image)
        → Conv5×5 + BN + ReLU → MaxPool → Dropout(0.25)
        → Conv3×3 + BN + ReLU → MaxPool → Dropout(0.25)
        → Conv3×3 + BN + ReLU → MaxPool → Dropout(0.25)
        → Flatten → FC(512) + ReLU → Dropout(0.50)
        → FC(num_classes)  →  Softmax
    """

    def __init__(self, num_classes: int = 2, dropout_conv: float = 0.25, dropout_fc: float = 0.50):
        super(MicroDopplerCNN, self).__init__()

        # ── Convolutional feature extractor ──────────────────────────────────
        self.features = nn.Sequential(
            # Block 1: large kernel to capture broad spectral patterns
            nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),      # H/2, W/2
            nn.Dropout2d(p=dropout_conv),

            # Block 2: medium kernel for finer rotor/wing signatures
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),      # H/4, W/4
            nn.Dropout2d(p=dropout_conv),

            # Block 3: distil high-level temporal features
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),      # H/8, W/8
            nn.Dropout2d(p=dropout_conv),
        )

        # Adaptive pool so any input resolution collapses to 4×4
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # ── Fully connected classifier ────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_fc),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    # ── Weight initialisation ────────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        return x  # raw logits; use CrossEntropyLoss during training

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return Softmax probabilities (for inference)."""
        return F.softmax(self.forward(x), dim=1)


# ── Quick architecture summary ───────────────────────────────────────────────
if __name__ == "__main__":
    model = MicroDopplerCNN(num_classes=2)
    print(model)

    dummy = torch.randn(4, 3, 128, 128)   # batch of 4 RGB spectrograms
    logits = model(dummy)
    probs  = model.predict_proba(dummy)
    print(f"\nInput  : {dummy.shape}")
    print(f"Logits : {logits.shape}")
    print(f"Probs  : {probs.shape}")
    print(f"\nClass labels → 0 = Bird, 1 = Drone")

    # Parameter count
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal params     : {total:,}")
    print(f"Trainable params : {train:,}")
