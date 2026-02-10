"""
MELD Dataset Manager
Downloads, extracts, and provides access to the MELD dataset for training.

MELD (Multimodal EmotionLines Dataset) contains ~13,000 utterances from
the TV show Friends, annotated with 7 emotions per utterance.

Structure after download:
    data/MELD/
    ├── train_sent_emo.csv
    ├── dev_sent_emo.csv
    ├── test_sent_emo.csv
    ├── train/   (video clips)
    ├── dev/     (video clips)
    └── test/    (video clips)
"""

import csv
import logging
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# MELD Google Drive file IDs (official, from declare-lab/MELD repo)
_GDRIVE_IDS = {
    "train": "1AXlByMyJjwM4SMqzanoMO8bFGzESgv2I",
    "dev":   "1kAC4CPFyPy6h4H68FULVKXpq__tMkh3R",
    "test":  "1tXPhRkMLLSYULtqGRIGKeLl9k5cRmjBn",
}

# Direct fallback URLs (MELD raw CSVs on GitHub)
_CSV_URLS = {
    "train": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
    "dev":   "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
    "test":  "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
}

EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTION_LABELS)}

# Map MELD labels → our taxonomy
MELD_TO_TAXONOMY = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "happy",
    "sadness": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}


class MELDDataset:
    """Manages MELD data download, parsing, and access."""

    def __init__(self, root_dir: str = "data/MELD"):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._splits = {}

    # ── Download ────────────────────────────────────────────────

    def download(self, splits=("train", "dev", "test"), videos: bool = True):
        """Download MELD dataset (CSVs and optionally video archives)."""
        for split in splits:
            csv_path = self.root / f"{split}_sent_emo.csv"
            if csv_path.exists():
                logger.info("CSV already exists: %s", csv_path)
                continue
            self._download_csv(split, csv_path)

        if videos:
            for split in splits:
                video_dir = self.root / split
                if video_dir.exists() and any(video_dir.iterdir()):
                    logger.info("Videos already exist: %s", video_dir)
                    continue
                self._download_videos(split)

    def _download_csv(self, split: str, dest: Path):
        """Download CSV from GitHub (fast, small files)."""
        url = _CSV_URLS.get(split)
        if not url:
            logger.error("Unknown split: %s", split)
            return

        logger.info("Downloading %s CSV...", split)
        try:
            import urllib.request
            urllib.request.urlretrieve(url, str(dest))
            logger.info("Saved: %s", dest)
        except Exception as exc:
            logger.error("Failed to download %s CSV: %s", split, exc)
            logger.info("Manual download: %s", url)

    def _download_videos(self, split: str):
        """Download video archive from Google Drive using gdown."""
        gdrive_id = _GDRIVE_IDS.get(split)
        if not gdrive_id:
            return

        zip_path = self.root / f"{split}_raw.zip"
        logger.info("Downloading %s videos from Google Drive (this may take a while)...", split)

        try:
            import gdown
            url = f"https://drive.google.com/uc?id={gdrive_id}"
            gdown.download(url, str(zip_path), quiet=False)
        except ImportError:
            logger.warning(
                "gdown not installed. Attempting download with urllib..."
            )
            try:
                self._download_gdrive_urllib(gdrive_id, zip_path)
            except Exception as exc:
                logger.error(
                    "Video download failed: %s\n"
                    "Please manually download from Google Drive ID: %s\n"
                    "and extract to: %s",
                    exc, gdrive_id, self.root / split,
                )
                return

        if zip_path.exists():
            logger.info("Extracting %s...", zip_path)
            try:
                with zipfile.ZipFile(str(zip_path), 'r') as zf:
                    zf.extractall(str(self.root))
                zip_path.unlink()
                logger.info("Extracted %s videos.", split)
            except zipfile.BadZipFile:
                logger.error("Bad zip file: %s. Try manual download.", zip_path)
                zip_path.unlink(missing_ok=True)

    @staticmethod
    def _download_gdrive_urllib(file_id: str, dest: Path):
        """Fallback Google Drive download without gdown."""
        import urllib.request
        url = f"https://drive.google.com/uc?export=download&id={file_id}"
        urllib.request.urlretrieve(url, str(dest))

    # ── Parsing ─────────────────────────────────────────────────

    def load_split(self, split: str) -> list[dict]:
        """
        Load a data split and return list of utterance dicts.

        Each dict: {
            'utterance': str,   # transcribed text
            'emotion': str,     # e.g. 'joy', 'anger'
            'emotion_idx': int, # index in EMOTION_LABELS
            'sentiment': str,
            'dialogue_id': int,
            'utterance_id': int,
            'speaker': str,
            'video_path': str | None,
        }
        """
        if split in self._splits:
            return self._splits[split]

        csv_path = self.root / f"{split}_sent_emo.csv"
        if not csv_path.exists():
            logger.error("CSV not found: %s. Run download() first.", csv_path)
            return []

        utterances = []
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                emotion = row.get("Emotion", "neutral").strip().lower()
                if emotion not in EMOTION_TO_IDX:
                    continue

                dia_id = int(row.get("Dialogue_ID", 0))
                utt_id = int(row.get("Utterance_ID", 0))

                # Video file naming convention in MELD
                video_name = f"dia{dia_id}_utt{utt_id}.mp4"
                video_path = self.root / split / video_name
                if not video_path.exists():
                    # Try alternative naming
                    video_path = self._find_video(split, dia_id, utt_id)

                utterances.append({
                    "utterance": row.get("Utterance", "").strip(),
                    "emotion": emotion,
                    "emotion_idx": EMOTION_TO_IDX[emotion],
                    "sentiment": row.get("Sentiment", "").strip().lower(),
                    "dialogue_id": dia_id,
                    "utterance_id": utt_id,
                    "speaker": row.get("Speaker", "").strip(),
                    "video_path": str(video_path) if video_path and video_path.exists() else None,
                })

        self._splits[split] = utterances
        logger.info("Loaded %d utterances from %s split.", len(utterances), split)
        return utterances

    def _find_video(self, split: str, dia_id: int, utt_id: int) -> Path | None:
        """Try to find video file with alternative naming."""
        video_dir = self.root / split
        if not video_dir.exists():
            return None
        patterns = [
            f"dia{dia_id}_utt{utt_id}.mp4",
            f"dia{dia_id:04d}_utt{utt_id:04d}.mp4",
        ]
        for pattern in patterns:
            p = video_dir / pattern
            if p.exists():
                return p
        return None

    # ── Audio extraction ────────────────────────────────────────

    @staticmethod
    def extract_audio(video_path: str, output_path: str, sr: int = 16000) -> bool:
        """Extract mono audio from video using ffmpeg."""
        try:
            cmd = [
                "ffmpeg", "-y", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", str(sr), "-ac", "1",
                output_path,
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30,
            )
            return result.returncode == 0
        except Exception as exc:
            logger.debug("Audio extraction failed for %s: %s", video_path, exc)
            return False

    def get_stats(self, split: str) -> dict:
        """Return emotion distribution for a split."""
        data = self.load_split(split)
        counts = {}
        for item in data:
            emo = item["emotion"]
            counts[emo] = counts.get(emo, 0) + 1
        total = len(data)
        return {
            "total": total,
            "distribution": {e: counts.get(e, 0) for e in EMOTION_LABELS},
            "with_video": sum(1 for d in data if d["video_path"] is not None),
        }
