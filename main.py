"""
╔══════════════════════════════════════════════════════════════════╗
║  EMOTIONAL TWIN  -  Interview Congruence Analyzer  (Demo v1)   ║
║                                                                ║
║  Real-time multimodal emotion analysis:                        ║
║    • Face  → DeepFace (CNN on OpenCV backend)                  ║
║    • Voice → librosa prosodic features + heuristic classifier  ║
║    • Text  → faster-whisper STT + DistilRoBERTa emotion model  ║
║    • Fusion → cosine-similarity congruence scoring             ║
║                                                                ║
║  Usage:  python main.py                                        ║
║  Quit:   press 'q' or ESC                                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

import logging
import queue
import sys
import threading
import time

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import sounddevice as sd

from config import Config
from analyzers.face_analyzer import FaceAnalyzer
from analyzers.voice_analyzer import VoiceAnalyzer
from analyzers.speech_analyzer import SpeechAnalyzer
from analyzers.text_analyzer import TextAnalyzer
from fusion.congruence import CongruenceEngine
from gui.overlay import OverlayRenderer

# ── Logging ─────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("emotional_twin")


# ── Default state factory ───────────────────────────────────────

def _default_emotion() -> dict:
    return {
        "dominant": "neutral",
        "scores": {e: (1.0 if e == "neutral" else 0.0)
                   for e in Config.EMOTIONS},
    }


# ── Main class ──────────────────────────────────────────────────

class EmotionalTwin:
    """Orchestrates all analysers, audio capture, and the GUI loop."""

    def __init__(self):
        self.cfg = Config()

        # Analysers
        self.face_analyzer = FaceAnalyzer(self.cfg.FACE_DETECTOR_BACKEND)
        self.voice_analyzer = VoiceAnalyzer()
        self.speech_analyzer = SpeechAnalyzer(
            model_size=self.cfg.WHISPER_MODEL_SIZE,
            language=self.cfg.WHISPER_LANGUAGE,
            device=self.cfg.WHISPER_DEVICE,
        )
        self.text_analyzer = TextAnalyzer(
            model_name=self.cfg.TEXT_EMOTION_MODEL,
            label_map=self.cfg.TEXT_EMOTION_MAP,
        )
        self.congruence = CongruenceEngine(self.cfg)
        self.overlay = OverlayRenderer(self.cfg)

        # Shared state (protected by lock)
        self._lock = threading.Lock()
        self._state = {
            "face_emotion": _default_emotion(),
            "voice_tone": _default_emotion(),
            "text_emotion": _default_emotion(),
            "transcription": "",
            "congruence_score": 0.0,
        }

        # Audio pipeline
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._running = False

    # ── State helpers ───────────────────────────────────────────

    def _get_state(self) -> dict:
        with self._lock:
            return {k: v for k, v in self._state.items()}

    def _update_state(self, **kwargs):
        with self._lock:
            self._state.update(kwargs)
            # Recompute congruence whenever any modality changes
            self._state["congruence_score"] = self.congruence.compute(
                self._state["face_emotion"],
                self._state["voice_tone"],
                self._state["text_emotion"],
            )

    # ── Audio callback (runs on sounddevice's thread) ───────────

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            logger.debug("Audio status: %s", status)
        self._audio_q.put(indata[:, 0].copy())  # mono channel

    # ── Audio processing loop (background thread) ───────────────

    def _audio_loop(self):
        """Accumulate audio chunks, then run voice + speech + text analysis."""
        chunk_samples = int(self.cfg.SAMPLE_RATE * self.cfg.AUDIO_CHUNK_SECONDS)
        buffer: list[np.ndarray] = []
        buffered = 0

        logger.info("Audio processing thread started.")

        while self._running:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            buffer.append(chunk)
            buffered += len(chunk)

            if buffered < chunk_samples:
                continue

            # Merge buffer
            audio = np.concatenate(buffer, axis=0).astype(np.float32)
            buffer.clear()
            buffered = 0

            sr = self.cfg.SAMPLE_RATE

            # 1) Voice tone (fast)
            voice_result = self.voice_analyzer.analyze(audio, sr)
            self._update_state(voice_tone=voice_result)

            # 2) Speech-to-text (slower)
            text = self.speech_analyzer.transcribe(audio, sr)
            if text:
                self._update_state(transcription=text)

                # 3) Text emotion (only if we got text)
                text_emo = self.text_analyzer.analyze(text)
                self._update_state(text_emotion=text_emo)

        logger.info("Audio processing thread stopped.")

    # ── Main run loop ───────────────────────────────────────────

    def run(self):
        self._running = True

        # Open camera
        cap = cv2.VideoCapture(self.cfg.CAMERA_INDEX)
        if not cap.isOpened():
            logger.error("Cannot open camera (index=%d).", self.cfg.CAMERA_INDEX)
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.FRAME_HEIGHT)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info("Camera opened: %dx%d", actual_w, actual_h)

        # Pre-load models with a loading screen
        self._show_loading(cap, "Loading models... please wait")
        self._load_all_models(cap)

        # Start audio stream
        try:
            audio_stream = sd.InputStream(
                samplerate=self.cfg.SAMPLE_RATE,
                channels=self.cfg.AUDIO_CHANNELS,
                dtype="float32",
                blocksize=int(self.cfg.SAMPLE_RATE * 0.1),
                callback=self._audio_callback,
            )
            audio_stream.start()
            logger.info("Audio stream started (sr=%d).", self.cfg.SAMPLE_RATE)
        except Exception as exc:
            logger.error("Cannot start audio stream: %s", exc)
            logger.error("Continuing without audio analysis.")
            audio_stream = None

        # Start audio processing thread
        audio_thread = threading.Thread(target=self._audio_loop, daemon=True)
        audio_thread.start()

        # Video loop
        frame_idx = 0
        fps_timer = time.time()
        fps = 0.0

        logger.info("=== Emotional Twin running.  Press 'q' or ESC to quit. ===")

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Frame capture failed, retrying...")
                    time.sleep(0.01)
                    continue

                # Face analysis every N frames
                if frame_idx % self.cfg.FACE_ANALYSIS_INTERVAL == 0:
                    face_result = self.face_analyzer.analyze(frame)
                    if face_result:
                        self._update_state(face_emotion=face_result)

                # Render overlay
                state = self._get_state()
                display = self.overlay.render(frame, state)

                # FPS counter
                now = time.time()
                if now - fps_timer >= 1.0:
                    fps = frame_idx / (now - fps_timer + 1e-9)
                    fps_timer = now
                    frame_idx = 0
                cv2.putText(display, f"FPS: {fps:.1f}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 0), 1)

                cv2.imshow(self.cfg.WINDOW_NAME, display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or ESC
                    break

                frame_idx += 1

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")

        # Cleanup
        self._running = False
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Emotional Twin shut down cleanly.")

    # ── Helpers ─────────────────────────────────────────────────

    def _show_loading(self, cap, message: str):
        ret, frame = cap.read()
        if not ret:
            return
        h, w = frame.shape[:2]
        overlay = np.zeros_like(frame)
        cv2.putText(overlay, message, (w // 6, h // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 180, 50), 2)
        blended = cv2.addWeighted(frame, 0.3, overlay, 1.0, 0)
        cv2.imshow(self.cfg.WINDOW_NAME, blended)
        cv2.waitKey(100)

    def _load_all_models(self, cap):
        """Pre-load heavy models so the first analysis isn't slow."""
        logger.info("Pre-loading models...")

        # Face model warmup
        ret, frame = cap.read()
        if ret:
            self.face_analyzer.warmup(frame)

        # Whisper model
        try:
            self.speech_analyzer._ensure_loaded()
        except Exception:
            pass

        # Text emotion model
        try:
            self.text_analyzer._ensure_loaded()
        except Exception:
            pass

        logger.info("All models loaded.")


# ── Entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("  +===============================================+")
    print("  |   EMOTIONAL TWIN - Interview Analyzer v1.0   |")
    print("  +===============================================+")
    print("  |  Starting multimodal analysis pipeline...     |")
    print("  |  Press 'q' or ESC to quit.                    |")
    print("  +===============================================+")
    print()

    twin = EmotionalTwin()
    twin.run()
