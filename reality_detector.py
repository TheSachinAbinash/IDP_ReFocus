"""
Re:Focus — Reality Detector

Main coordinator. Manages two parallel processing modes:

    BACKGROUND mode (continuous):
        Vision and audio run continuously. Live confidence scores are
        passed to the APVF engine on every cycle for display in the
        overlay. No formal decision is issued; no session is logged.
        Mirrors the ESP32 idle state: sensors and RTOS tasks running,
        waiting for a button interrupt.

    TRIGGERED mode (R key):
        Snapshots the current vision and audio confidence scores,
        runs a formal APVF evaluation, records latency, logs the
        session, and displays the REAL / NOT REAL result.
        Mirrors the Reality Check button GPIO interrupt handler.

Additional controls:
    C — user correction (negative reward signal → APVF recalibration)
    Q — quit

Threading model:
    Main thread   : video capture + vision inference + UI rendering
    Audio thread  : background audio capture + classification (daemon)
"""

import cv2
import time
import threading
from config import VIDEO_CONFIG, REALITY_CHECK_CONFIG, COLORS
from vision_detector import VisionDetector
from audio_classifier import AudioClassifier
from motion_detector import MotionDetector
from apvf_engine import APVFEngine
from session_logger import SessionLogger
from ui_renderer import UIRenderer


class RealityDetector:
    """
    Central coordinator for the Re:Focus PC simulator.
    """

    def __init__(self):
        print("[RealityDetector] Initialising modules...")

        self.vision    = VisionDetector()
        self.audio     = AudioClassifier()
        self.motion    = MotionDetector()
        self.apvf      = APVFEngine()
        self.logger    = SessionLogger()
        self.ui        = UIRenderer(apvf=self.apvf, logger=self.logger)

        # Camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  VIDEO_CONFIG['width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['height'])
        self.cap.set(cv2.CAP_PROP_FPS,          VIDEO_CONFIG['fps'])

        # Background inference state
        self._bg_vision_scores: dict = {'real_human': 0.0, 'empty_room': 1.0, 'objects_only': 0.0}
        self._bg_audio_scores:  dict = {'speech': 0.0, 'noise': 0.0, 'silence': 1.0}
        self._bg_combined: float = 0.0
        self._last_inference_time: float = 0.0
        self._inference_interval = VIDEO_CONFIG['inference_interval']

        # Triggered check state
        self._last_result: dict | None = None
        self._last_result_time: float = 0.0
        self._last_session_index: int = -1
        self._result_display_duration = REALITY_CHECK_CONFIG['result_display_duration']

        # Timing
        self._fps: float = 0.0
        self._start_time: float = time.time()

        print("[RealityDetector] All modules ready.")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Main execution loop."""
        self.ui.create_window()
        audio_thread = self.audio.start_listening()

        prev_frame_time = time.time()

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[RealityDetector] Camera read failed.")
                    break

                # Resize to processing resolution
                proc = cv2.resize(
                    frame,
                    (VIDEO_CONFIG['process_width'], VIDEO_CONFIG['process_height'])
                )

                # --- Background inference (throttled) ---
                now = time.time()
                if now - self._last_inference_time >= self._inference_interval:
                    proc, self._bg_vision_scores = self.vision.detect(proc)
                    self._last_inference_time = now
                else:
                    # Still annotate frame with last known detections
                    proc, _ = self.vision.detect(proc)

                proc, motion_detected, motion_area = self.motion.detect(proc)

                # Update background audio scores (non-blocking read)
                audio_scores = self.audio.get_scores()
                if audio_scores:
                    self._bg_audio_scores = audio_scores

                # Compute live background APVF score (display only, not logged)
                bg_result = self.apvf.evaluate(
                    vision_score=self._bg_vision_scores['real_human'],
                    audio_score=self._bg_audio_scores['speech'],
                )
                self._bg_combined = bg_result['combined']

                # Upscale back to display resolution
                display = cv2.resize(proc, (VIDEO_CONFIG['width'], VIDEO_CONFIG['height']))

                # --- FPS ---
                self._fps = 1.0 / max((now - prev_frame_time), 1e-6)
                prev_frame_time = now

                # --- Determine if triggered result is still showing ---
                show_result = (
                    self._last_result is not None and
                    now - self._last_result_time < self._result_display_duration
                )

                # --- Render UI ---
                display = self.ui.render(
                    frame=display,
                    fps=self._fps,
                    vision_scores=self._bg_vision_scores,
                    audio_scores=self._bg_audio_scores,
                    bg_combined=self._bg_combined,
                    motion_detected=motion_detected,
                    volume=self.audio.get_volume(),
                    triggered_result=self._last_result if show_result else None,
                )

                cv2.imshow(self.ui.window_name, display)

                # --- Keyboard handling ---
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r') or key == ord('R'):
                    self._trigger_reality_check()
                elif key == ord('c') or key == ord('C'):
                    self._record_user_correction()

        except KeyboardInterrupt:
            print("\n[RealityDetector] Interrupted.")
        except Exception as e:
            import traceback
            print(f"[RealityDetector] Error: {e}")
            traceback.print_exc()
        finally:
            self._cleanup()

    # ------------------------------------------------------------------
    # Triggered Reality Check (R key)
    # ------------------------------------------------------------------

    def _trigger_reality_check(self) -> None:
        """
        Formal Reality Check — mirrors the GPIO button interrupt.

        Takes a snapshot of the current vision and audio confidence,
        runs the APVF evaluation, logs the session, and cues the UI
        to display the result.
        """
        t_start = time.perf_counter()

        v_score = self._bg_vision_scores['real_human']
        a_score = self._bg_audio_scores['speech']

        result = self.apvf.evaluate(
            vision_score=v_score,
            audio_score=a_score,
        )

        # Total end-to-end latency from trigger to result ready
        latency_ms = (time.perf_counter() - t_start) * 1000
        result['latency_ms'] = round(latency_ms, 1)

        # Log the session
        idx = self.logger.log(
            vision_score=v_score,
            audio_score=a_score,
            combined_score=result['combined'],
            decision=result['decision'],
            threshold=result['threshold'],
            veto_triggered=result['veto_triggered'],
            latency_ms=latency_ms,
        )

        self._last_result = result
        self._last_result_time = time.time()
        self._last_session_index = idx

        print(
            f"[Reality Check] {result['decision']} "
            f"(V={v_score:.2f} A={a_score:.2f} "
            f"C={result['combined']:.3f} "
            f"thr={result['threshold']:.3f} "
            f"latency={latency_ms:.0f}ms)"
        )

    # ------------------------------------------------------------------
    # User correction (C key)
    # ------------------------------------------------------------------

    def _record_user_correction(self) -> None:
        """
        Record a user correction for the most recent triggered check.
        Sends a negative reward signal to the APVF engine.
        Mirrors the 'user correction' button on the ESP32 companion app.
        """
        if self._last_session_index < 0:
            print("[Correction] No recent session to correct.")
            return

        self.apvf.record_correction(was_correct=False)
        self.logger.mark_correction(self._last_session_index, was_correct=False)
        print(
            f"[Correction] Recorded. "
            f"New threshold: {self.apvf.get_threshold():.3f} "
            f"(corrections in window: {self.apvf.get_corrections_in_window()}/"
            f"{self.apvf._recalibrate_every})"
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup(self) -> None:
        print("[RealityDetector] Cleaning up...")
        self.audio.stop()
        self.cap.release()
        cv2.destroyAllWindows()
        print("[RealityDetector] Done.")
