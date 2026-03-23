"""
Re:Focus — UI Renderer

Renders the complete simulator interface over the live camera feed.

Layout (1280×720):
    ┌─────────────────────────────────────────────────────────────────┐
    │  HEADER BAR  — Re:Focus title, mode badge, FPS, volume          │
    ├─────────────────────────────────────────────────┬───────────────┤
    │                                                 │  SIDE PANEL   │
    │            CAMERA FEED                          │  Vision bar   │
    │         (with detection overlays)               │  Audio bar    │
    │                                                 │  Combined bar │
    │                                                 │  Threshold    │
    │                                                 │  ─────────    │
    │         RESULT CARD (when triggered)            │  Sessions     │
    │                                                 │  Stats        │
    ├─────────────────────────────────────────────────┴───────────────┤
    │  FOOTER BAR  — Controls legend                                   │
    └─────────────────────────────────────────────────────────────────┘
"""

import cv2
import numpy as np
import time
from datetime import datetime
from config import UI_CONFIG, COLORS, VISION_CONFIG


# Panel geometry constants
_W, _H         = 1280, 720
_HEADER_H      = 52
_FOOTER_H      = 32
_SIDE_W        = 260
_FEED_W        = _W - _SIDE_W           # 1020
_FEED_H        = _H - _HEADER_H - _FOOTER_H  # 636

# Side panel origin
_SP_X          = _FEED_W
_SP_Y          = _HEADER_H

# Result card geometry (centred in feed area)
_CARD_W        = 480
_CARD_H        = 160
_CARD_X        = (_FEED_W - _CARD_W) // 2
_CARD_Y        = (_FEED_H - _CARD_H) // 2 + _HEADER_H


class UIRenderer:
    """
    Stateless renderer — all mutable display state is passed in per frame.
    """

    def __init__(self, apvf, logger):
        self._apvf   = apvf
        self._logger = logger
        self.window_name = UI_CONFIG['window_name']

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_window(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, _W, _H)

    def render(
        self,
        frame: np.ndarray,
        fps: float,
        vision_scores: dict,
        audio_scores: dict,
        bg_combined: float,
        motion_detected: bool,
        volume: float,
        triggered_result: dict | None,
    ) -> np.ndarray:
        """
        Composite all UI elements onto frame and return it.
        """
        # Ensure correct dimensions
        if frame.shape[1] != _W or frame.shape[0] != _H:
            frame = cv2.resize(frame, (_W, _H))

        canvas = frame.copy()

        self._draw_header(canvas, fps, volume, motion_detected)
        self._draw_side_panel(canvas, vision_scores, audio_scores, bg_combined)
        self._draw_footer(canvas)

        if triggered_result is not None:
            self._draw_result_card(canvas, triggered_result)

        return canvas

    # ------------------------------------------------------------------
    # Header bar
    # ------------------------------------------------------------------

    def _draw_header(
        self,
        canvas: np.ndarray,
        fps: float,
        volume: float,
        motion_detected: bool,
    ) -> None:
        # Dark strip
        cv2.rectangle(canvas, (0, 0), (_W, _HEADER_H), COLORS['panel_bg'], -1)
        cv2.line(canvas, (0, _HEADER_H), (_W, _HEADER_H), COLORS['panel_border'], 1)

        # Title
        cv2.putText(
            canvas, 'Re:Focus', (16, 34),
            cv2.FONT_HERSHEY_DUPLEX, 1.0,
            COLORS['title_accent'], 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, 'Reality Detection Simulator', (160, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            COLORS['text_secondary'], 1, cv2.LINE_AA,
        )

        # Right side: mode badge + FPS + volume
        badge_label = f"Vision: {self._apvf_mode_label()}"
        cv2.putText(
            canvas, badge_label, (_W - 420, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            COLORS['text_muted'], 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"FPS: {fps:.0f}", (_W - 420, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            COLORS['text_secondary'], 1, cv2.LINE_AA,
        )

        # Volume indicator
        vol_db = min(1.0, volume * 40)
        bar_x = _W - 240
        self._draw_bar(canvas, bar_x, 14, 180, 10, vol_db, COLORS['bar_audio'], label="VOL")

        # Motion indicator
        if motion_detected:
            cv2.putText(
                canvas, '● MOTION', (_W - 240, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                COLORS['motion_box'], 1, cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Side panel
    # ------------------------------------------------------------------

    def _draw_side_panel(
        self,
        canvas: np.ndarray,
        vision_scores: dict,
        audio_scores: dict,
        bg_combined: float,
    ) -> None:
        # Panel background
        cv2.rectangle(
            canvas,
            (_SP_X, _SP_Y),
            (_W, _H - _FOOTER_H),
            (12, 12, 12),
            -1,
        )
        cv2.line(
            canvas,
            (_SP_X, _SP_Y), (_SP_X, _H - _FOOTER_H),
            COLORS['panel_border'], 1,
        )

        y = _SP_Y + 18

        # --- Section: Live scores ---
        self._sp_section_header(canvas, _SP_X + 10, y, "LIVE SCORES")
        y += 22

        # Vision score
        v_score = vision_scores.get('real_human', 0.0)
        self._sp_label_bar(canvas, _SP_X + 10, y, "Vision (human)", v_score, COLORS['bar_vision'])
        y += 36

        # Audio score
        a_score = audio_scores.get('speech', 0.0)
        self._sp_label_bar(canvas, _SP_X + 10, y, "Audio (speech)", a_score, COLORS['bar_audio'])
        y += 36

        # Combined score
        self._sp_label_bar(canvas, _SP_X + 10, y, "Combined", bg_combined, COLORS['bar_combined'])
        y += 36

        # Threshold marker
        threshold = self._apvf.get_threshold()
        self._sp_label_bar(
            canvas, _SP_X + 10, y, "Threshold",
            threshold, COLORS['bar_threshold'],
            is_threshold=True,
        )
        y += 36

        # Vision sub-scores
        y += 4
        self._sp_section_header(canvas, _SP_X + 10, y, "VISION BREAKDOWN")
        y += 20
        for cls, color in [
            ('real_human',   (50, 200, 50)),
            ('empty_room',   (120, 120, 120)),
            ('objects_only', (50, 120, 200)),
        ]:
            sc = vision_scores.get(cls, 0.0)
            label = cls.replace('_', ' ').title()
            self._sp_mini_bar(canvas, _SP_X + 10, y, label, sc, color)
            y += 20

        # Audio sub-scores
        y += 6
        self._sp_section_header(canvas, _SP_X + 10, y, "AUDIO BREAKDOWN")
        y += 20
        for cls, color in [
            ('speech',  (180, 80, 220)),
            ('noise',   (80, 150, 220)),
            ('silence', (80, 80, 80)),
        ]:
            sc = audio_scores.get(cls, 0.0)
            self._sp_mini_bar(canvas, _SP_X + 10, y, cls.title(), sc, color)
            y += 20

        # Divider
        y += 10
        cv2.line(canvas, (_SP_X + 10, y), (_W - 10, y), COLORS['panel_border'], 1)
        y += 12

        # APVF state
        self._sp_section_header(canvas, _SP_X + 10, y, "APVF STATE")
        y += 20
        interactions = self._apvf.get_interaction_count()
        corrections  = self._apvf.get_corrections_in_window()
        window_size  = self._apvf.recalibrate_every
        next_recal   = window_size - (interactions % window_size)

        self._sp_kv(canvas, _SP_X + 10, y, "Threshold",     f"{threshold:.3f}")
        y += 18
        self._sp_kv(canvas, _SP_X + 10, y, "Interactions",  str(interactions))
        y += 18
        self._sp_kv(canvas, _SP_X + 10, y, "Corrections",   f"{corrections}/{window_size}")
        y += 18
        self._sp_kv(canvas, _SP_X + 10, y, "Next recal in", f"{next_recal}")
        y += 22

        # Session stats
        cv2.line(canvas, (_SP_X + 10, y), (_W - 10, y), COLORS['panel_border'], 1)
        y += 12
        self._sp_section_header(canvas, _SP_X + 10, y, "SESSION LOG")
        y += 20
        stats = self._logger.get_stats()
        total = stats.get('total', 0)
        if total:
            self._sp_kv(canvas, _SP_X + 10, y, "Total checks",   str(total))
            y += 18
            self._sp_kv(canvas, _SP_X + 10, y, "REAL",           str(stats.get('real', 0)))
            y += 18
            self._sp_kv(canvas, _SP_X + 10, y, "NOT REAL",       str(stats.get('not_real', 0)))
            y += 18
            self._sp_kv(canvas, _SP_X + 10, y, "Avg latency",    f"{stats.get('avg_latency_ms', 0):.0f}ms")
        else:
            cv2.putText(
                canvas, "No sessions yet", (_SP_X + 10, y + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                COLORS['text_muted'], 1, cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Triggered result card
    # ------------------------------------------------------------------

    def _draw_result_card(self, canvas: np.ndarray, result: dict) -> None:
        decision = result['decision']

        if decision == 'REAL':
            bg_color     = COLORS['real_bg']
            border_color = COLORS['real_border']
            text_color   = COLORS['real_text']
            icon         = 'REAL'
        elif decision == 'NOT REAL':
            bg_color     = COLORS['not_real_bg']
            border_color = COLORS['not_real_border']
            text_color   = COLORS['not_real_text']
            icon         = 'NOT REAL'
        else:
            bg_color     = COLORS['low_conf_bg']
            border_color = COLORS['low_conf_border']
            text_color   = COLORS['low_conf_text']
            icon         = 'LOW CONFIDENCE'

        x1, y1 = _CARD_X, _CARD_Y
        x2, y2 = x1 + _CARD_W, y1 + _CARD_H

        # Semi-transparent card background
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
        cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, 2, cv2.LINE_AA)

        # Decision label
        (dw, dh), _ = cv2.getTextSize(icon, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)
        cv2.putText(
            canvas, icon,
            (x1 + (_CARD_W - dw) // 2, y1 + 52),
            cv2.FONT_HERSHEY_DUPLEX, 1.4,
            text_color, 2, cv2.LINE_AA,
        )

        # Confidence bar
        combined = result.get('combined', 0.0)
        threshold = result.get('threshold', 0.80)
        bar_x = x1 + 20
        bar_y = y1 + 70
        bar_w = _CARD_W - 40
        bar_h = 14
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLORS['bar_bg'], -1)
        fill_w = int(combined * bar_w)
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), border_color, -1)
        # Threshold tick
        tick_x = bar_x + int(threshold * bar_w)
        cv2.line(canvas, (tick_x, bar_y - 3), (tick_x, bar_y + bar_h + 3), COLORS['bar_threshold'], 2)
        cv2.putText(
            canvas, f"{combined:.0%}", (bar_x + fill_w + 4, bar_y + 11),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS['text_secondary'], 1, cv2.LINE_AA,
        )

        # Score breakdown
        v  = result.get('vision_score', 0.0)
        a  = result.get('audio_score', 0.0)
        lat = result.get('latency_ms', 0.0)
        veto = result.get('veto_triggered', False)
        detail = f"V={v:.2f}  A={a:.2f}  C={combined:.3f}  {lat:.0f}ms"
        if veto:
            detail += "  [VETO]"
        (detail_w, _), _ = cv2.getTextSize(detail, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(
            canvas, detail,
            (x1 + (_CARD_W - detail_w) // 2, y1 + 106),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            COLORS['text_secondary'], 1, cv2.LINE_AA,
        )

        # Press C to correct hint
        hint = "Press C to correct"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(
            canvas, hint,
            (x1 + (_CARD_W - hw) // 2, y1 + 130),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            COLORS['text_muted'], 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Footer bar
    # ------------------------------------------------------------------

    def _draw_footer(self, canvas: np.ndarray) -> None:
        y0 = _H - _FOOTER_H
        cv2.rectangle(canvas, (0, y0), (_W, _H), COLORS['panel_bg'], -1)
        cv2.line(canvas, (0, y0), (_W, y0), COLORS['panel_border'], 1)

        controls = (
            "R — Reality Check   |   "
            "C — Correct last result (trains APVF)   |   "
            "Q — Quit"
        )
        cv2.putText(
            canvas, controls, (16, y0 + 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            COLORS['text_secondary'], 1, cv2.LINE_AA,
        )
        # Timestamp right-aligned
        ts = datetime.now().strftime("%H:%M:%S")
        (tw, _), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(
            canvas, ts, (_W - tw - 16, y0 + 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            COLORS['text_muted'], 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Side panel helpers
    # ------------------------------------------------------------------

    def _sp_section_header(
        self, canvas: np.ndarray, x: int, y: int, text: str
    ) -> None:
        cv2.putText(
            canvas, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36,
            COLORS['text_muted'], 1, cv2.LINE_AA,
        )

    def _sp_label_bar(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        label: str,
        value: float,
        color: tuple,
        is_threshold: bool = False,
    ) -> None:
        bar_w = _SIDE_W - 24
        bar_h = 10

        # Label + value
        cv2.putText(
            canvas, label, (x, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            COLORS['text_secondary'], 1, cv2.LINE_AA,
        )
        val_str = f"{value:.3f}"
        (vw, _), _ = cv2.getTextSize(val_str, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(
            canvas, val_str, (x + bar_w - vw, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            color, 1, cv2.LINE_AA,
        )

        # Bar
        bar_y = y + 14
        cv2.rectangle(canvas, (x, bar_y), (x + bar_w, bar_y + bar_h), COLORS['bar_bg'], -1)
        if is_threshold:
            # Draw as a tick/marker instead of a fill bar
            tick_x = x + int(value * bar_w)
            cv2.line(canvas, (tick_x, bar_y - 2), (tick_x, bar_y + bar_h + 2), color, 2)
        else:
            fill = max(0, min(bar_w, int(value * bar_w)))
            if fill > 0:
                cv2.rectangle(canvas, (x, bar_y), (x + fill, bar_y + bar_h), color, -1)

    def _sp_mini_bar(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        label: str,
        value: float,
        color: tuple,
    ) -> None:
        bar_w = _SIDE_W - 24
        bar_h = 6

        cv2.putText(
            canvas, label, (x, y + 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.33,
            COLORS['text_muted'], 1, cv2.LINE_AA,
        )
        val_str = f"{value:.2f}"
        (vw, _), _ = cv2.getTextSize(val_str, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)
        cv2.putText(
            canvas, val_str, (x + bar_w - vw, y + 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.33,
            color, 1, cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (x, y + 9), (x + bar_w, y + 9 + bar_h), COLORS['bar_bg'], -1)
        fill = max(0, min(bar_w, int(value * bar_w)))
        if fill > 0:
            cv2.rectangle(canvas, (x, y + 9), (x + fill, y + 9 + bar_h), color, -1)

    def _sp_kv(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        key: str,
        value: str,
    ) -> None:
        cv2.putText(
            canvas, key + ":", (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
            COLORS['text_muted'], 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, value, (x + 110, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
            COLORS['text_secondary'], 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Shared bar helper
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_bar(
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        value: float,
        color: tuple,
        label: str = "",
    ) -> None:
        cv2.rectangle(canvas, (x, y), (x + width, y + height), COLORS['bar_bg'], -1)
        fill = max(0, min(width, int(value * width)))
        if fill > 0:
            cv2.rectangle(canvas, (x, y), (x + fill, y + height), color, -1)
        if label:
            cv2.putText(
                canvas, label, (x - 30, y + height - 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                COLORS['text_muted'], 1, cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _apvf_mode_label(self) -> str:
        from vision_detector import VisionDetector
        # Imported lazily to avoid circular deps at module load time
        # Just return a static string derived from config; actual mode
        # is shown in console output at startup.
        return "Trained" if (
            __import__('os').path.exists(
                __import__('config').VISION_CONFIG['trained_model_path']
            )
        ) else "SSD fallback"
