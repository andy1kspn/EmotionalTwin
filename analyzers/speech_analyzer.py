"""
Speech-to-Text Analyzer
Uses faster-whisper for efficient local transcription (no API key needed).
Falls back to a dummy transcriber if faster-whisper is unavailable.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


class SpeechAnalyzer:
    """Transcribe speech from raw audio using Whisper."""

    def __init__(self, model_size: str = "base", language: str = "en",
                 device: str = "auto"):
        self._model_size = model_size
        self._language = language
        self._device = device
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel

            compute = self._device
            if compute == "auto":
                try:
                    import torch
                    compute = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    compute = "cpu"

            cpu_threads = 4 if compute == "cpu" else 1
            self._model = WhisperModel(
                self._model_size,
                device=compute,
                compute_type="int8" if compute == "cpu" else "float16",
                cpu_threads=cpu_threads,
            )
            logger.info(
                "faster-whisper loaded (model=%s, device=%s).",
                self._model_size, compute,
            )
        except ImportError:
            logger.warning(
                "faster-whisper not installed. Transcription disabled. "
                "Run: pip install faster-whisper"
            )

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        """
        Transcribe a mono audio segment.

        Args:
            audio: 1-D float32 array, amplitude in [-1, 1].
            sr: sample rate (should be 16000 for Whisper).

        Returns:
            Transcribed text string (may be empty if silence detected).
        """
        self._ensure_loaded()

        if self._model is None:
            return ""

        # Ensure correct dtype
        audio = audio.astype(np.float32)

        # Skip near-silent audio
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.005:
            return ""

        try:
            segments, info = self._model.transcribe(
                audio,
                language=self._language,
                beam_size=3,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=200,
                ),
            )
            text_parts = [seg.text.strip() for seg in segments]
            full_text = " ".join(text_parts).strip()
            return full_text

        except Exception as exc:
            logger.debug("Transcription error: %s", exc)
            return ""
