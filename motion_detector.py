"""
Re:Focus — Motion Detector (supporting signal)

Background motion detection using MOG2 background subtraction.
In the Re:Focus system, motion is a secondary/supporting signal — it
does not directly influence the APVF decision, but is shown in the
overlay as contextual information for the user.

The core detection logic is unchanged from v2.0; only naming and
output format have been aligned with the Re:Focus codebase.
"""

import cv2
import numpy as np
from config import MOTION_CONFIG, COLORS


class MotionDetector:
    """
    MOG2-based motion detector.

    Usage:
        detector = MotionDetector()
        annotated_frame, motion_detected, area = detector.detect(frame)
    """

    def __init__(self):
        self._fgbg = cv2.createBackgroundSubtractorMOG2(
            history=MOTION_CONFIG['history'],
            varThreshold=MOTION_CONFIG['var_threshold'],
        )
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            MOTION_CONFIG['kernel_size'],
        )
        self._motion_count: int = 0
        self._last_area: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, bool, float]:
        """
        Detect motion in frame.

        Returns:
            (annotated_frame, motion_detected, largest_contour_area)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fgmask = self._fgbg.apply(gray)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, self._kernel)

        contours, _ = cv2.findContours(
            fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_detected = False
        largest_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > MOTION_CONFIG['min_contour_area']:
                motion_detected = True
                largest_area = max(largest_area, area)
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(
                    frame, (x, y), (x + w, y + h),
                    COLORS['motion_box'], 1,
                )

        if motion_detected:
            self._motion_count += 1
        self._last_area = largest_area

        return frame, motion_detected, largest_area

    def get_motion_count(self) -> int:
        return self._motion_count

    def get_last_area(self) -> float:
        return self._last_area
