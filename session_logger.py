"""
Re:Focus — Session Logger

Persists anonymised session deltas to a local JSON file.
The schema mirrors the SPIFFS session log format on the ESP32, so logs
produced here can be directly compared with hardware session exports.

Each entry corresponds to one formal Reality Check (R key press).
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Optional
from config import SESSION_CONFIG


class SessionLogger:
    """
    Append-only session log with rotation.

    Schema per entry (matches ESP32 SPIFFS delta format):
        ts          : ISO-8601 UTC timestamp
        vision      : vision branch confidence [0.0, 1.0]
        audio       : audio branch confidence [0.0, 1.0]
        combined    : APVF combined score
        decision    : 'REAL' | 'NOT REAL' | 'LOW CONFIDENCE'
        threshold   : adaptive threshold at time of decision
        veto        : true if cross-modal veto was triggered
        latency_ms  : total pipeline latency in milliseconds
        corrected   : null until user provides feedback, then true/false
    """

    def __init__(self):
        self._log_path = SESSION_CONFIG['log_path']
        self._max_entries = SESSION_CONFIG['max_entries']
        self._entries: list[dict] = []
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(
        self,
        vision_score: float,
        audio_score: float,
        combined_score: float,
        decision: str,
        threshold: float,
        veto_triggered: bool,
        latency_ms: float,
    ) -> int:
        """
        Append a new session entry. Returns the entry index.
        """
        entry = {
            'ts':          datetime.now(timezone.utc).isoformat(),
            'vision':      round(vision_score, 4),
            'audio':       round(audio_score, 4),
            'combined':    round(combined_score, 4),
            'decision':    decision,
            'threshold':   round(threshold, 4),
            'veto':        veto_triggered,
            'latency_ms':  round(latency_ms, 1),
            'corrected':   None,        # Populated later via mark_correction()
        }
        self._entries.append(entry)

        # Rotate: keep only the last max_entries
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]

        self._save()
        return len(self._entries) - 1

    def mark_correction(self, index: int, was_correct: bool) -> None:
        """
        Record whether the user confirmed (True) or corrected (False)
        the decision at the given entry index.
        """
        if 0 <= index < len(self._entries):
            self._entries[index]['corrected'] = was_correct
            self._save()

    def get_recent(self, n: int = 10) -> list[dict]:
        """Return the n most recent session entries."""
        return self._entries[-n:]

    def get_stats(self) -> dict:
        """
        Compute aggregate statistics across all logged sessions.
        """
        total = len(self._entries)
        if total == 0:
            return {'total': 0}

        real_count = sum(1 for e in self._entries if e['decision'] == 'REAL')
        veto_count = sum(1 for e in self._entries if e['veto'])
        corrected_entries = [e for e in self._entries if e['corrected'] is not None]
        correction_count = sum(1 for e in corrected_entries if e['corrected'] is False)
        latencies = [e['latency_ms'] for e in self._entries]

        return {
            'total':             total,
            'real':              real_count,
            'not_real':          total - real_count,
            'veto_triggered':    veto_count,
            'corrections':       correction_count,
            'avg_latency_ms':    round(sum(latencies) / len(latencies), 1),
            'max_latency_ms':    round(max(latencies), 1),
        }

    def get_total(self) -> int:
        return len(self._entries)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not os.path.exists(self._log_path):
            return
        try:
            with open(self._log_path, 'r') as f:
                self._entries = json.load(f)
            print(f"[Session] Loaded {len(self._entries)} previous session(s).")
        except (json.JSONDecodeError, IOError) as e:
            print(f"[Session] Could not load log ({e}), starting fresh.")
            self._entries = []

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        try:
            with open(self._log_path, 'w') as f:
                json.dump(self._entries, f, indent=2)
        except IOError as e:
            print(f"[Session] Could not save log: {e}")
