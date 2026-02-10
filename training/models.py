"""
Trainable Models for Emotional Twin

1. VoiceEmotionNet  - MLP that classifies emotions from 34-dim voice features
2. FusionNet        - MLP that fuses face + voice + text features for
                      final emotion prediction and congruence scoring
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VoiceEmotionNet(nn.Module):
    """
    MLP classifier: 34-dim voice features → 7 emotion classes.

    Architecture:
        Input(34) → Linear(128) → ReLU → Dropout → BatchNorm
                   → Linear(64)  → ReLU → Dropout → BatchNorm
                   → Linear(7)   → output logits
    """

    def __init__(self, input_dim: int = 34, num_classes: int = 7,
                 dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(128),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(64),

            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns logits (N, num_classes)."""
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=-1)


class FusionNet(nn.Module):
    """
    Multimodal fusion MLP: face(7) + voice(7) + text(7) = 21-dim → 7 emotions.

    Also outputs a 'confidence' scalar used for congruence scoring.

    Architecture:
        Input(21) → Linear(64) → ReLU → Dropout
                   → Linear(32) → ReLU → Dropout
                   → heads:
                       emotion_head: Linear(7)  → emotion logits
                       congruence_head: Linear(1) → sigmoid → [0,1]
    """

    def __init__(self, num_classes: int = 7, dropout: float = 0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(21, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(64),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.emotion_head = nn.Linear(32, num_classes)
        self.congruence_head = nn.Linear(32, 1)

    def forward(self, face: torch.Tensor, voice: torch.Tensor,
                text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            face:  (N, 7) emotion probabilities from face analyzer
            voice: (N, 7) emotion probabilities from voice analyzer
            text:  (N, 7) emotion probabilities from text analyzer

        Returns:
            emotion_logits: (N, 7)
            congruence:     (N, 1) in [0, 1]
        """
        x = torch.cat([face, voice, text], dim=-1)  # (N, 21)
        shared = self.shared(x)
        emotion_logits = self.emotion_head(shared)
        congruence = torch.sigmoid(self.congruence_head(shared))
        return emotion_logits, congruence

    def predict(self, face: torch.Tensor, voice: torch.Tensor,
                text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns emotion probabilities + congruence score."""
        with torch.no_grad():
            logits, cong = self.forward(face, voice, text)
            probs = F.softmax(logits, dim=-1)
            return probs, cong


def save_model(model: nn.Module, path: str, metadata: dict | None = None):
    """Save model weights and optional metadata."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_class": model.__class__.__name__,
        "metadata": metadata or {},
    }
    torch.save(checkpoint, path)


def load_model(model: nn.Module, path: str) -> dict:
    """Load model weights. Returns metadata dict."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint.get("metadata", {})
