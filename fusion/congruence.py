"""
Congruence Engine
Computes an "Emotional Congruence Score" by measuring alignment
between face, voice, and text emotion distributions.

Score interpretation:
  0.85 - 1.00  →  High congruence (emotions well-aligned)
  0.55 - 0.84  →  Moderate congruence (some mismatch)
  0.00 - 0.54  →  Low congruence (significant mismatch, possible stress/deception)
"""

import numpy as np
from config import Config


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, clipped to [0, 1]."""
    dot = np.dot(a, b)
    norm = (np.linalg.norm(a) * np.linalg.norm(b))
    if norm < 1e-9:
        return 0.0
    return float(np.clip(dot / norm, 0.0, 1.0))


def _to_vector(scores: dict, emotion_keys: list[str]) -> np.ndarray:
    """Convert an emotion score dict to a fixed-order numpy vector."""
    return np.array([scores.get(e, 0.0) for e in emotion_keys], dtype=np.float64)


class CongruenceEngine:
    """Multimodal emotional congruence scorer."""

    def __init__(self, config: Config | None = None):
        cfg = config or Config()
        self._emotions = cfg.EMOTIONS
        self._w_fv = cfg.WEIGHT_FACE_VOICE
        self._w_ft = cfg.WEIGHT_FACE_TEXT
        self._w_vt = cfg.WEIGHT_VOICE_TEXT

    def compute(
        self,
        face_emotion: dict,
        voice_tone: dict,
        text_emotion: dict,
    ) -> float:
        """
        Compute the congruence score in [0, 1].

        Args:
            face_emotion: {'dominant': str, 'scores': {str: float}}
            voice_tone:   {'dominant': str, 'scores': {str: float}}
            text_emotion: {'dominant': str, 'scores': {str: float}}

        Returns:
            Congruence score (float, 0 = misaligned, 1 = perfectly aligned).
        """
        face_vec = _to_vector(face_emotion.get("scores", {}), self._emotions)
        voice_vec = _to_vector(voice_tone.get("scores", {}), self._emotions)
        text_vec = _to_vector(text_emotion.get("scores", {}), self._emotions)

        sim_fv = _cosine_similarity(face_vec, voice_vec)
        sim_ft = _cosine_similarity(face_vec, text_vec)
        sim_vt = _cosine_similarity(voice_vec, text_vec)

        weighted = (
            self._w_fv * sim_fv
            + self._w_ft * sim_ft
            + self._w_vt * sim_vt
        )

        return float(np.clip(weighted, 0.0, 1.0))

    @staticmethod
    def interpret(score: float) -> tuple[str, str]:
        """
        Return (label, color_key) for a congruence score.

        color_key is one of 'green', 'yellow', 'red'.
        """
        if score >= 0.85:
            return "HIGH", "green"
        elif score >= 0.55:
            return "MODERATE", "yellow"
        else:
            return "LOW", "red"
