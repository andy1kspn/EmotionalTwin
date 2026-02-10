"""
GUI Overlay Renderer
Draws a real-time dashboard overlay on OpenCV frames.
"""

import cv2
import numpy as np
from config import Config


class OverlayRenderer:
    """Renders the analysis dashboard on top of the camera frame."""

    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()
        self._font = cv2.FONT_HERSHEY_SIMPLEX
        self._font_bold = cv2.FONT_HERSHEY_DUPLEX

    # ── public API ──────────────────────────────────────────────────

    def render(self, frame: np.ndarray, state: dict) -> np.ndarray:
        """
        Draw the full overlay and return the composited frame.

        Args:
            frame: BGR image from camera.
            state: shared state dict with keys:
                face_emotion, voice_tone, text_emotion,
                transcription, congruence_score
        """
        h, w = frame.shape[:2]
        canvas = frame.copy()

        # Draw face bounding box
        self._draw_face_box(canvas, state.get("face_emotion", {}))

        # Right-side panel
        panel_w = self.cfg.PANEL_WIDTH
        panel = np.full((h, panel_w, 3), self.cfg.COLOR_PANEL, dtype=np.uint8)
        y = self._draw_header(panel, 0)
        y = self._draw_divider(panel, y, panel_w)

        # Face emotion section
        y = self._draw_section(panel, y, "FACE EMOTION",
                               state.get("face_emotion", {}))
        y = self._draw_divider(panel, y, panel_w)

        # Voice tone section
        y = self._draw_section(panel, y, "VOICE TONE",
                               state.get("voice_tone", {}))
        y = self._draw_divider(panel, y, panel_w)

        # Text emotion section
        y = self._draw_section(panel, y, "TEXT EMOTION",
                               state.get("text_emotion", {}))
        y = self._draw_divider(panel, y, panel_w)

        # Congruence score
        y = self._draw_congruence(panel, y, state.get("congruence_score", 0.0))

        # Blend panel onto canvas
        panel_region = canvas[:h, w - panel_w:w]
        alpha = self.cfg.PANEL_BG_ALPHA
        blended = cv2.addWeighted(panel[:h], alpha, panel_region, 1 - alpha, 0)
        canvas[:h, w - panel_w:w] = blended

        # Bottom transcription bar
        self._draw_transcription(canvas, state.get("transcription", ""))

        return canvas

    # ── private drawing helpers ─────────────────────────────────────

    def _draw_face_box(self, frame: np.ndarray, face_emo: dict):
        box = face_emo.get("face_box")
        if not box:
            return
        x, y, bw, bh = box
        if bw < 10 or bh < 10:
            return
        dominant = face_emo.get("dominant", "neutral")
        color = self._emotion_color(dominant)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(frame, dominant.upper(), (x, y - 8),
                    self._font, 0.6, color, 2)

    def _draw_header(self, panel: np.ndarray, y: int) -> int:
        y += 35
        cv2.putText(panel, "EMOTIONAL TWIN", (15, y),
                    self._font_bold, 0.75, self.cfg.COLOR_ACCENT, 2)
        y += 22
        cv2.putText(panel, "Interview Congruence Analyzer", (15, y),
                    self._font, 0.42, self.cfg.COLOR_TEXT, 1)
        y += 15
        return y

    def _draw_divider(self, panel: np.ndarray, y: int, width: int) -> int:
        y += 8
        cv2.line(panel, (10, y), (width - 10, y), self.cfg.COLOR_DIVIDER, 1)
        y += 8
        return y

    def _draw_section(self, panel: np.ndarray, y: int,
                      title: str, emo_data: dict) -> int:
        scores = emo_data.get("scores", {})
        dominant = emo_data.get("dominant", "neutral")

        # Section title + dominant label
        y += 20
        cv2.putText(panel, title, (15, y),
                    self._font, 0.5, self.cfg.COLOR_ACCENT, 1)
        dom_color = self._emotion_color(dominant)
        cv2.putText(panel, dominant.upper(), (200, y),
                    self._font_bold, 0.5, dom_color, 1)
        y += 8

        # Emotion bars (top 4 by score)
        sorted_emos = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for emo, val in sorted_emos[:4]:
            y += 20
            label = f"{emo[:8]:>8s}"
            cv2.putText(panel, label, (20, y),
                        self._font, 0.4, self.cfg.COLOR_TEXT, 1)

            bar_x = 110
            bar_w = int(val * self.cfg.BAR_MAX_WIDTH)
            bar_h = self.cfg.BAR_HEIGHT

            # Background bar
            cv2.rectangle(
                panel,
                (bar_x, y - bar_h + 3),
                (bar_x + self.cfg.BAR_MAX_WIDTH, y + 3),
                self.cfg.COLOR_BAR_BG, -1,
            )
            # Filled bar
            if bar_w > 0:
                color = self._emotion_color(emo)
                cv2.rectangle(
                    panel,
                    (bar_x, y - bar_h + 3),
                    (bar_x + bar_w, y + 3),
                    color, -1,
                )
            # Percentage
            pct = f"{val * 100:.0f}%"
            cv2.putText(panel, pct,
                        (bar_x + self.cfg.BAR_MAX_WIDTH + 8, y),
                        self._font, 0.38, self.cfg.COLOR_TEXT, 1)
        y += 5
        return y

    def _draw_congruence(self, panel: np.ndarray, y: int,
                         score: float) -> int:
        from fusion.congruence import CongruenceEngine

        label, color_key = CongruenceEngine.interpret(score)
        color_map = {
            "green": self.cfg.COLOR_GREEN,
            "yellow": self.cfg.COLOR_YELLOW,
            "red": self.cfg.COLOR_RED,
        }
        bar_color = color_map.get(color_key, self.cfg.COLOR_ACCENT)

        y += 25
        cv2.putText(panel, "CONGRUENCE SCORE", (15, y),
                    self._font, 0.55, self.cfg.COLOR_ACCENT, 1)
        y += 28

        # Large score display
        score_text = f"{score * 100:.0f}%"
        cv2.putText(panel, score_text, (15, y),
                    self._font_bold, 1.2, bar_color, 2)
        cv2.putText(panel, label, (130, y),
                    self._font, 0.65, bar_color, 2)
        y += 20

        # Full-width bar
        bar_x, bar_end = 15, self.cfg.PANEL_WIDTH - 20
        bar_full = bar_end - bar_x
        cv2.rectangle(panel, (bar_x, y), (bar_end, y + 12),
                      self.cfg.COLOR_BAR_BG, -1)
        filled = int(score * bar_full)
        if filled > 0:
            cv2.rectangle(panel, (bar_x, y), (bar_x + filled, y + 12),
                          bar_color, -1)
        y += 20
        return y

    def _draw_transcription(self, frame: np.ndarray, text: str):
        h, w = frame.shape[:2]
        bar_h = 50
        # Semi-transparent bottom bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        display_text = text if text else "[Listening...]"
        # Truncate to fit
        max_chars = (w - 40) // 10
        if len(display_text) > max_chars:
            display_text = "..." + display_text[-(max_chars - 3):]

        cv2.putText(frame, display_text, (15, h - 18),
                    self._font, 0.5, self.cfg.COLOR_TEXT, 1)

    @staticmethod
    def _emotion_color(emotion: str) -> tuple:
        """Return a BGR color for the given emotion label."""
        colors = {
            "angry":    (60, 60, 230),
            "disgust":  (50, 160, 50),
            "fear":     (180, 100, 200),
            "happy":    (50, 210, 255),
            "sad":      (200, 150, 80),
            "surprise": (80, 220, 220),
            "neutral":  (180, 180, 180),
        }
        return colors.get(emotion, (180, 180, 180))
