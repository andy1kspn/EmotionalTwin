"""
Multimodal Feature Extractor
Extracts features from MELD utterances for training voice and fusion models.

Features per utterance:
  - Voice: 34-dim prosodic vector (MFCCs, energy, pitch, ZCR, spectral)
  - Face:  7-dim emotion probability vector (from DeepFace)
  - Text:  7-dim emotion probability vector (from DistilRoBERTa)
"""

import logging
import os
import pickle
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract and cache multimodal features from MELD utterances."""

    def __init__(self, cache_dir: str = "data/features", sr: int = 16000):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sr = sr
        self._librosa = None
        self._face_analyzer = None
        self._text_pipeline = None

    # ── Voice Features (34-dim) ─────────────────────────────────

    def extract_voice_features(self, audio: np.ndarray) -> np.ndarray | None:
        """
        Extract a 34-dim prosodic feature vector from audio.

        Features:
          - 13 MFCC means + 13 MFCC stds = 26
          - RMS energy mean + std = 2
          - Pitch (F0) mean + std = 2
          - ZCR mean + std = 2
          - Spectral centroid mean + std = 2
        Total = 34 features
        """
        if self._librosa is None:
            import librosa
            self._librosa = librosa

        librosa = self._librosa

        if len(audio) < self.sr * 0.3:
            return None

        audio = audio.astype(np.float32)
        features = []

        # MFCCs (13 coefficients)
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=13)
        features.extend(np.mean(mfccs, axis=1))  # 13
        features.extend(np.std(mfccs, axis=1))   # 13

        # RMS energy
        rms = librosa.feature.rms(y=audio)[0]
        features.append(np.mean(rms))
        features.append(np.std(rms))

        # Pitch (F0)
        f0, _, _ = librosa.pyin(audio, fmin=50, fmax=500, sr=self.sr)
        f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([150.0])
        if len(f0_valid) == 0:
            f0_valid = np.array([150.0])
        features.append(np.mean(f0_valid))
        features.append(np.std(f0_valid) if len(f0_valid) > 1 else 0.0)

        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        features.append(np.mean(zcr))
        features.append(np.std(zcr))

        # Spectral Centroid
        sc = librosa.feature.spectral_centroid(y=audio, sr=self.sr)[0]
        features.append(np.mean(sc))
        features.append(np.std(sc))

        return np.array(features, dtype=np.float32)

    def extract_voice_from_file(self, audio_path: str) -> np.ndarray | None:
        """Load audio file and extract voice features."""
        if self._librosa is None:
            import librosa
            self._librosa = librosa
        try:
            audio, _ = self._librosa.load(audio_path, sr=self.sr, mono=True)
            return self.extract_voice_features(audio)
        except Exception as exc:
            logger.debug("Cannot load audio %s: %s", audio_path, exc)
            return None

    # ── Face Features (7-dim) ───────────────────────────────────

    def extract_face_features(self, video_path: str,
                              max_frames: int = 5) -> np.ndarray | None:
        """
        Extract averaged face emotion probabilities from video frames.

        Samples up to `max_frames` evenly spaced frames and averages
        DeepFace emotion predictions.
        """
        try:
            import cv2
        except ImportError:
            return None

        if not os.path.exists(video_path):
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            cap.release()
            return None

        # Sample frame indices
        indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames),
                              dtype=int)

        emotion_vectors = []
        emotions_order = ["angry", "disgust", "fear", "happy", "sad",
                          "surprise", "neutral"]

        if self._face_analyzer is None:
            try:
                from deepface import DeepFace
                self._face_analyzer = DeepFace
            except ImportError:
                logger.warning("DeepFace not available for face feature extraction.")
                cap.release()
                return None

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            try:
                results = self._face_analyzer.analyze(
                    frame, actions=["emotion"],
                    enforce_detection=False,
                    detector_backend="opencv",
                    silent=True,
                )
                if results:
                    result = results[0] if isinstance(results, list) else results
                    emo = result.get("emotion", {})
                    vec = np.array([emo.get(e, 0.0) for e in emotions_order])
                    vec = vec / (vec.sum() + 1e-9)
                    emotion_vectors.append(vec)
            except Exception:
                continue

        cap.release()

        if not emotion_vectors:
            return None

        return np.mean(emotion_vectors, axis=0).astype(np.float32)

    # ── Text Features (7-dim) ──────────────────────────────────

    def extract_text_features(self, text: str) -> np.ndarray | None:
        """Extract emotion probability vector from text using transformer."""
        if not text or len(text.strip()) < 3:
            return None

        if self._text_pipeline is None:
            try:
                from transformers import pipeline as hf_pipeline
                self._text_pipeline = hf_pipeline(
                    "text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base",
                    top_k=None,
                    device=-1,
                )
            except ImportError:
                logger.warning("transformers not available for text features.")
                return None

        label_map = {
            "anger": 0, "disgust": 1, "fear": 2, "joy": 3,
            "sadness": 4, "surprise": 5, "neutral": 6,
        }

        try:
            results = self._text_pipeline(text[:512])
            raw = results[0] if isinstance(results, list) else results
            if isinstance(raw, dict):
                raw = [raw]

            vec = np.zeros(7, dtype=np.float32)
            for item in raw:
                label = item["label"].lower()
                idx = label_map.get(label)
                if idx is not None:
                    vec[idx] = item["score"]

            total = vec.sum()
            if total > 0:
                vec = vec / total
            return vec

        except Exception as exc:
            logger.debug("Text feature extraction failed: %s", exc)
            return None

    # ── Batch extraction with caching ──────────────────────────

    def extract_all(self, utterances: list[dict], split_name: str,
                    extract_face: bool = True,
                    extract_voice: bool = True,
                    extract_text: bool = True,
                    audio_dir: str | None = None) -> dict:
        """
        Extract features for all utterances in a split.

        Returns:
            {
                'voice_features': np.ndarray (N, 34) or None,
                'face_features': np.ndarray (N, 7) or None,
                'text_features': np.ndarray (N, 7) or None,
                'labels': np.ndarray (N,),
                'valid_mask': np.ndarray (N,) bool,
                'utterances': list[str],
            }
        """
        cache_path = self.cache_dir / f"{split_name}_features.pkl"
        if cache_path.exists():
            logger.info("Loading cached features: %s", cache_path)
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        from tqdm import tqdm

        n = len(utterances)
        voice_feats = np.zeros((n, 34), dtype=np.float32) if extract_voice else None
        face_feats = np.zeros((n, 7), dtype=np.float32) if extract_face else None
        text_feats = np.zeros((n, 7), dtype=np.float32) if extract_text else None
        labels = np.zeros(n, dtype=np.int64)
        valid = np.ones(n, dtype=bool)
        texts = []

        logger.info("Extracting features for %d utterances (%s)...", n, split_name)

        for i, utt in enumerate(tqdm(utterances, desc=f"Features ({split_name})")):
            labels[i] = utt["emotion_idx"]
            texts.append(utt["utterance"])

            # Text features
            if extract_text:
                tf = self.extract_text_features(utt["utterance"])
                if tf is not None:
                    text_feats[i] = tf

            # Voice features (from extracted audio)
            if extract_voice and audio_dir:
                audio_path = os.path.join(
                    audio_dir,
                    f"dia{utt['dialogue_id']}_utt{utt['utterance_id']}.wav"
                )
                if os.path.exists(audio_path):
                    vf = self.extract_voice_from_file(audio_path)
                    if vf is not None:
                        voice_feats[i] = vf
                    else:
                        valid[i] = False
                else:
                    valid[i] = False

            # Face features (from video)
            if extract_face and utt.get("video_path"):
                ff = self.extract_face_features(utt["video_path"])
                if ff is not None:
                    face_feats[i] = ff

        result = {
            "voice_features": voice_feats,
            "face_features": face_feats,
            "text_features": text_feats,
            "labels": labels,
            "valid_mask": valid,
            "utterances": texts,
        }

        # Cache
        with open(cache_path, "wb") as f:
            pickle.dump(result, f)
        logger.info("Features cached to: %s", cache_path)

        return result
