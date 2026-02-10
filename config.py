"""
Emotional Twin - Configuration
All tunable parameters for the system.
"""


class Config:
    # ── Audio Settings ──────────────────────────────────────────────
    SAMPLE_RATE = 16000           # Hz - required by Whisper
    AUDIO_CHUNK_SECONDS = 4       # seconds of audio per analysis cycle
    AUDIO_CHANNELS = 1

    # ── Video Settings ──────────────────────────────────────────────
    CAMERA_INDEX = 0
    FACE_ANALYSIS_INTERVAL = 8    # analyze face every N frames (lower = more CPU)
    FRAME_WIDTH = 960
    FRAME_HEIGHT = 540

    # ── Model Settings ──────────────────────────────────────────────
    WHISPER_MODEL_SIZE = "base"   # tiny | base | small | medium | large-v2
    WHISPER_LANGUAGE = "en"       # None for auto-detect, "ro" for Romanian
    WHISPER_DEVICE = "auto"       # auto | cpu | cuda

    FACE_DETECTOR_BACKEND = "opencv"  # opencv | ssd | mtcnn | retinaface
    TEXT_EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

    # ── Emotion Taxonomy (common across all modalities) ─────────────
    EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    # Mapping from text-emotion model labels → our taxonomy
    TEXT_EMOTION_MAP = {
        "anger": "angry",
        "disgust": "disgust",
        "fear": "fear",
        "joy": "happy",
        "sadness": "sad",
        "surprise": "surprise",
        "neutral": "neutral",
    }

    # ── Congruence Weights ──────────────────────────────────────────
    WEIGHT_FACE_VOICE = 0.35
    WEIGHT_FACE_TEXT = 0.35
    WEIGHT_VOICE_TEXT = 0.30

    # ── GUI / Overlay ───────────────────────────────────────────────
    WINDOW_NAME = "Emotional Twin - Interview Analyzer"
    PANEL_WIDTH = 400
    PANEL_BG_ALPHA = 0.75
    FONT_SCALE = 0.55
    BAR_HEIGHT = 14
    BAR_MAX_WIDTH = 160

    # Color palette (BGR for OpenCV)
    COLOR_BG = (30, 30, 30)
    COLOR_PANEL = (40, 40, 40)
    COLOR_TEXT = (230, 230, 230)
    COLOR_ACCENT = (255, 180, 50)       # gold
    COLOR_GREEN = (80, 220, 100)
    COLOR_YELLOW = (50, 220, 220)
    COLOR_RED = (60, 60, 230)
    COLOR_BAR_BG = (70, 70, 70)
    COLOR_DIVIDER = (80, 80, 80)
