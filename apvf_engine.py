"""
Re:Focus — Adaptive Perceptual Verification Framework (APVF)

This module is the direct Python equivalent of the C++ APVF engine running
on the ESP32 firmware. All fusion logic, threshold arithmetic, and persistence
behaviour are intentionally identical so that simulator outputs are
reproducible on the hardware.

Key responsibilities:
    - Weighted sensor fusion (60% vision, 40% audio)
    - Cross-modal false-positive veto
    - RL-inspired adaptive threshold recalibration
    - State persistence across sessions (mirrors SPIFFS on ESP32)
"""

import json
import os
import time
from config import APVF_CONFIG


class APVFEngine:
    """
    Adaptive Perceptual Verification Framework.

    Usage:
        engine = APVFEngine()
        result = engine.evaluate(vision_score=0.88, audio_score=0.82)
        print(result)
        # {'decision': 'REAL', 'combined': 0.856, 'threshold': 0.80,
        #   'veto_triggered': False, 'low_confidence': False}

        # After user confirms or corrects:
        engine.record_correction(was_correct=False)
    """

    def __init__(self):
        self.vision_weight   = APVF_CONFIG['vision_weight']
        self.audio_weight    = APVF_CONFIG['audio_weight']
        self.veto_threshold  = APVF_CONFIG['veto_threshold']
        self.threshold_min   = APVF_CONFIG['threshold_min']
        self.threshold_max   = APVF_CONFIG['threshold_max']
        self.recalibrate_every = APVF_CONFIG['recalibrate_every']
        self.correction_weight = APVF_CONFIG['correction_weight']

        # Sliding window of correction events (1 = corrected, 0 = confirmed)
        self._correction_history: list[int] = []
        self._interaction_count: int = 0
        self._threshold: float = APVF_CONFIG['initial_threshold']

        # Low-confidence band from config
        from config import REALITY_CHECK_CONFIG
        self._low_conf_lo, self._low_conf_hi = REALITY_CHECK_CONFIG['low_confidence_band']

        # Load persisted state if it exists
        self._state_path = APVF_CONFIG['state_path']
        self._load_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        vision_score: float,
        audio_score: float,
    ) -> dict:
        """
        Run a full APVF evaluation.

        Args:
            vision_score: Vision branch confidence [0.0, 1.0]
                          (Real Human probability from vision model)
            audio_score:  Audio branch confidence [0.0, 1.0]
                          (Speech probability from audio classifier)

        Returns:
            dict with keys:
                decision        : 'REAL' | 'NOT REAL' | 'LOW CONFIDENCE'
                combined        : weighted combined score
                threshold       : current adaptive threshold
                veto_triggered  : True if cross-modal veto overrode result
                low_confidence  : True if score fell in the uncertainty band
                vision_score    : echoed back for logging
                audio_score     : echoed back for logging
        """
        start = time.perf_counter()

        # 1. Cross-modal veto — if either branch is strongly negative,
        #    it overrides a borderline combined score.
        #    Mirrors: if (v < 0.25 || a < 0.25) return 0.0f;
        veto_triggered = False
        if vision_score < self.veto_threshold or audio_score < self.veto_threshold:
            combined = 0.0
            veto_triggered = True
        else:
            # 2. Weighted fusion
            #    Combined = 0.60 × V + 0.40 × A
            combined = (
                self.vision_weight * vision_score +
                self.audio_weight  * audio_score
            )

        # 3. Decision
        low_confidence = False
        if combined >= self._threshold:
            decision = 'REAL'
        elif self._low_conf_lo <= combined < self._low_conf_hi:
            decision = 'LOW CONFIDENCE'
            low_confidence = True
        else:
            decision = 'NOT REAL'

        latency_ms = (time.perf_counter() - start) * 1000

        return {
            'decision':       decision,
            'combined':       round(combined, 4),
            'threshold':      round(self._threshold, 4),
            'veto_triggered': veto_triggered,
            'low_confidence': low_confidence,
            'vision_score':   round(vision_score, 4),
            'audio_score':    round(audio_score, 4),
            'latency_ms':     round(latency_ms, 2),
        }

    def record_correction(self, was_correct: bool) -> None:
        """
        Record whether the user confirmed (True) or corrected (False)
        the most recent APVF decision.

        Mirrors the RL-inspired reward mechanism:
            confirmed  → +reward  (threshold unchanged or relaxed slightly)
            corrected  → -penalty (threshold tightened)

        Recalibration fires every `recalibrate_every` interactions.
        """
        self._correction_history.append(0 if was_correct else 1)
        # Keep only the last N entries (sliding window)
        if len(self._correction_history) > self.recalibrate_every:
            self._correction_history = self._correction_history[-self.recalibrate_every:]

        self._interaction_count += 1

        if self._interaction_count % self.recalibrate_every == 0:
            self._recalibrate()

        self._save_state()

    def get_threshold(self) -> float:
        """Return the current adaptive threshold."""
        return round(self._threshold, 4)

    def get_interaction_count(self) -> int:
        return self._interaction_count

    def get_corrections_in_window(self) -> int:
        """Number of corrections in the current sliding window."""
        return sum(self._correction_history)

    def reset(self) -> None:
        """Factory reset — restores initial threshold and clears history."""
        self._threshold = APVF_CONFIG['initial_threshold']
        self._correction_history = []
        self._interaction_count = 0
        self._save_state()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _recalibrate(self) -> None:
        """
        Adjust threshold based on recent correction rate.

        Mirrors the C++ adaptive threshold update:
            rate = sum(history) / WINDOW
            threshold = constrain(BASE + rate * 0.15, 0.65, 0.92)

        Higher correction rate → higher threshold (more cautious).
        Lower correction rate → threshold drifts back toward BASE.
        """
        if not self._correction_history:
            return

        correction_rate = sum(self._correction_history) / len(self._correction_history)
        base = APVF_CONFIG['initial_threshold']
        new_threshold = base + correction_rate * self.correction_weight
        self._threshold = max(self.threshold_min, min(self.threshold_max, new_threshold))
        print(
            f"[APVF] Recalibrated — correction rate: {correction_rate:.2f} "
            f"→ threshold: {self._threshold:.3f}"
        )

    def _load_state(self) -> None:
        """Load persisted threshold and history from disk."""
        if not os.path.exists(self._state_path):
            return
        try:
            with open(self._state_path, 'r') as f:
                state = json.load(f)
            self._threshold = state.get('threshold', APVF_CONFIG['initial_threshold'])
            self._correction_history = state.get('correction_history', [])
            self._interaction_count = state.get('interaction_count', 0)
            print(
                f"[APVF] State loaded — threshold: {self._threshold:.3f}, "
                f"interactions: {self._interaction_count}"
            )
        except (json.JSONDecodeError, KeyError, IOError) as e:
            print(f"[APVF] Could not load state ({e}), using defaults.")

    def _save_state(self) -> None:
        """Persist threshold and history to disk."""
        os.makedirs(os.path.dirname(self._state_path), exist_ok=True)
        state = {
            'threshold': self._threshold,
            'correction_history': self._correction_history,
            'interaction_count': self._interaction_count,
        }
        try:
            with open(self._state_path, 'w') as f:
                json.dump(state, f, indent=2)
        except IOError as e:
            print(f"[APVF] Could not save state: {e}")
