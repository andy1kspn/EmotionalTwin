"""
Text Emotion Analyzer
Uses a HuggingFace transformer model to classify emotion from text.
Default model: j-hartmann/emotion-english-distilroberta-base
(anger, disgust, fear, joy, neutral, sadness, surprise)
"""

import logging

logger = logging.getLogger(__name__)

# Default mapping from model labels → our unified taxonomy
_DEFAULT_LABEL_MAP = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "happy",
    "sadness": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}


class TextAnalyzer:
    """Classify emotion from transcribed text."""

    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base",
                 label_map: dict | None = None):
        self._model_name = model_name
        self._label_map = label_map or _DEFAULT_LABEL_MAP
        self._pipeline = None

    def _ensure_loaded(self):
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline as hf_pipeline
            self._pipeline = hf_pipeline(
                "text-classification",
                model=self._model_name,
                top_k=None,  # return all labels with scores
                device=-1,   # CPU  (use 0 for GPU)
            )
            logger.info("Text emotion model loaded: %s", self._model_name)
        except ImportError:
            logger.error(
                "transformers/torch not installed. "
                "Run: pip install transformers torch"
            )
            raise

    def analyze(self, text: str) -> dict:
        """
        Classify emotion of the given text.

        Args:
            text: transcribed speech string.

        Returns:
            {'dominant': str, 'scores': {str: float}}
            Scores are mapped to our unified emotion taxonomy.
        """
        if not text or len(text.strip()) < 3:
            return {
                "dominant": "neutral",
                "scores": {v: (1.0 if v == "neutral" else 0.0)
                           for v in self._label_map.values()},
            }

        self._ensure_loaded()

        try:
            results = self._pipeline(text[:512])  # truncate to model max
            if not results:
                return self._neutral()

            raw = results[0] if isinstance(results, list) else results
            # raw is a list of {'label': ..., 'score': ...}
            if isinstance(raw, dict):
                raw = [raw]

            scores = {}
            for item in raw:
                label = item["label"].lower()
                mapped = self._label_map.get(label, label)
                scores[mapped] = scores.get(mapped, 0.0) + item["score"]

            # Ensure all taxonomy emotions are present
            for emo in self._label_map.values():
                scores.setdefault(emo, 0.0)

            # Normalize
            total = sum(scores.values()) or 1.0
            scores = {k: v / total for k, v in scores.items()}
            dominant = max(scores, key=scores.get)

            return {"dominant": dominant, "scores": scores}

        except Exception as exc:
            logger.debug("Text analysis error: %s", exc)
            return self._neutral()

    def _neutral(self) -> dict:
        return {
            "dominant": "neutral",
            "scores": {v: (1.0 if v == "neutral" else 0.0)
                       for v in self._label_map.values()},
        }
