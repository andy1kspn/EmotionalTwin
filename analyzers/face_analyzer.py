"""
Face Emotion Analyzer
Uses DeepFace to detect dominant facial emotion from video frames.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


class FaceAnalyzer:
    """Detects facial emotions using DeepFace with configurable backend."""

    def __init__(self, detector_backend: str = "opencv"):
        self._backend = detector_backend
        self._ready = False
        self._warmup_done = False

    def _ensure_loaded(self):
        """Lazy-load DeepFace on first call (avoids slow import at startup)."""
        if not self._ready:
            try:
                from deepface import DeepFace  # noqa: F811
                self._df = DeepFace
                self._ready = True
                logger.info("DeepFace loaded successfully.")
            except ImportError:
                logger.error(
                    "DeepFace not installed. Run: pip install deepface tf-keras"
                )
                raise

    def warmup(self, frame: np.ndarray):
        """Run a single analysis to pre-load model weights (call once)."""
        if self._warmup_done:
            return
        self._ensure_loaded()
        try:
            self._df.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend=self._backend,
                silent=True,
            )
            self._warmup_done = True
            logger.info("FaceAnalyzer warmup complete.")
        except Exception as exc:
            logger.warning("FaceAnalyzer warmup failed: %s", exc)

    def analyze(self, frame: np.ndarray) -> dict | None:
        """
        Analyze a BGR frame and return emotion distribution.

        Returns:
            {
                'dominant': str,          # e.g. 'happy'
                'scores': {str: float},   # emotion → probability [0-1]
                'face_box': (x, y, w, h)  # bounding box or None
            }
            or None if no face detected / analysis fails.
        """
        self._ensure_loaded()
        try:
            results = self._df.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend=self._backend,
                silent=True,
            )
            if not results:
                return None

            result = results[0] if isinstance(results, list) else results
            raw_emotions = result.get("emotion", {})
            dominant = result.get("dominant_emotion", "neutral")

            # Normalize to [0, 1]
            scores = {}
            total = sum(raw_emotions.values()) or 1.0
            for emo, val in raw_emotions.items():
                scores[emo] = val / total

            # Extract bounding box
            region = result.get("region", {})
            face_box = None
            if region:
                face_box = (
                    region.get("x", 0),
                    region.get("y", 0),
                    region.get("w", 0),
                    region.get("h", 0),
                )

            return {
                "dominant": dominant,
                "scores": scores,
                "face_box": face_box,
            }

        except Exception as exc:
            logger.debug("Face analysis failed: %s", exc)
            return None
