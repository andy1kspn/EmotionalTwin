"""
Voice Tone Analyzer
Extracts prosodic features via librosa and maps them to emotion scores.

NOTE: This demo uses a feature-based heuristic classifier.
For production, replace with a trained SER model (e.g. wav2vec2 fine-tuned
on IEMOCAP/RAVDESS) or an MLPClassifier trained on MELD/CMU-MOSEI audio.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

# Emotion profiles: each emotion is characterised by typical ranges of
# normalised prosodic features.  Values are (center, spread) used to
# compute Gaussian-like soft scores.
#   features: energy, pitch_mean, pitch_std, zcr, spectral_centroid
_PROFILES = {
    "angry":    {"energy": (0.75, 0.20), "pitch": (0.70, 0.20), "pitch_var": (0.60, 0.25), "zcr": (0.65, 0.20), "centroid": (0.70, 0.20)},
    "disgust":  {"energy": (0.40, 0.20), "pitch": (0.35, 0.20), "pitch_var": (0.30, 0.20), "zcr": (0.40, 0.20), "centroid": (0.35, 0.20)},
    "fear":     {"energy": (0.55, 0.20), "pitch": (0.65, 0.20), "pitch_var": (0.70, 0.20), "zcr": (0.55, 0.20), "centroid": (0.60, 0.20)},
    "happy":    {"energy": (0.70, 0.20), "pitch": (0.65, 0.20), "pitch_var": (0.55, 0.20), "zcr": (0.55, 0.20), "centroid": (0.65, 0.20)},
    "sad":      {"energy": (0.25, 0.20), "pitch": (0.30, 0.20), "pitch_var": (0.20, 0.15), "zcr": (0.30, 0.20), "centroid": (0.30, 0.20)},
    "surprise": {"energy": (0.65, 0.20), "pitch": (0.75, 0.20), "pitch_var": (0.75, 0.20), "zcr": (0.60, 0.20), "centroid": (0.65, 0.20)},
    "neutral":  {"energy": (0.45, 0.20), "pitch": (0.45, 0.15), "pitch_var": (0.35, 0.15), "zcr": (0.45, 0.15), "centroid": (0.45, 0.15)},
}


def _gaussian_score(value: float, center: float, spread: float) -> float:
    """Unnormalized Gaussian-like soft score."""
    return float(np.exp(-0.5 * ((value - center) / max(spread, 1e-6)) ** 2))


def _normalize_feature(value: float, low: float, high: float) -> float:
    """Min-max normalise a feature to [0, 1]."""
    if high - low < 1e-9:
        return 0.5
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


class VoiceAnalyzer:
    """Prosodic-feature-based voice emotion classifier."""

    def __init__(self):
        self._librosa = None

    def _ensure_loaded(self):
        if self._librosa is None:
            import librosa  # noqa: F811
            self._librosa = librosa
            logger.info("librosa loaded.")

    def _extract_features(self, audio: np.ndarray, sr: int) -> dict | None:
        """Extract normalised prosodic features from raw audio."""
        self._ensure_loaded()
        librosa = self._librosa

        if len(audio) < sr * 0.3:  # less than 300 ms → skip
            return None

        audio = audio.astype(np.float32)

        # RMS energy
        rms = librosa.feature.rms(y=audio)[0]
        energy = float(np.mean(rms))

        # Fundamental frequency (F0) via pyin
        f0, voiced_flag, _ = librosa.pyin(
            audio, fmin=50, fmax=500, sr=sr
        )
        f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        pitch_mean = float(np.mean(f0_valid)) if len(f0_valid) > 0 else 0.0
        pitch_std = float(np.std(f0_valid)) if len(f0_valid) > 1 else 0.0

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        zcr_mean = float(np.mean(zcr))

        # Spectral centroid
        sc = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        centroid_mean = float(np.mean(sc))

        # Normalise to [0, 1] using typical speech ranges
        return {
            "energy":   _normalize_feature(energy, 0.0, 0.15),
            "pitch":    _normalize_feature(pitch_mean, 80, 400),
            "pitch_var": _normalize_feature(pitch_std, 0, 100),
            "zcr":      _normalize_feature(zcr_mean, 0.0, 0.15),
            "centroid": _normalize_feature(centroid_mean, 500, 5000),
        }

    def analyze(self, audio: np.ndarray, sr: int) -> dict:
        """
        Analyze an audio segment and return emotion distribution.

        Args:
            audio: 1-D float32 array (mono, amplitude in [-1, 1]).
            sr: sample rate in Hz.

        Returns:
            {'dominant': str, 'scores': {str: float}}
        """
        features = self._extract_features(audio, sr)

        if features is None:
            return {
                "dominant": "neutral",
                "scores": {e: (1.0 if e == "neutral" else 0.0) for e in _PROFILES},
            }

        # Score each emotion using Gaussian profiles
        raw_scores = {}
        for emotion, profile in _PROFILES.items():
            score = 1.0
            for feat_name, (center, spread) in profile.items():
                feat_val = features.get(feat_name, 0.5)
                score *= _gaussian_score(feat_val, center, spread)
            raw_scores[emotion] = score

        # Normalise to probability distribution
        total = sum(raw_scores.values()) or 1e-9
        scores = {e: v / total for e, v in raw_scores.items()}
        dominant = max(scores, key=scores.get)

        return {"dominant": dominant, "scores": scores}
