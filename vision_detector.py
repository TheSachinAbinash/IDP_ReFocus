"""
Re:Focus — Vision Detector

Produces a 3-class confidence distribution over:
    real_human   — a real person is present in the frame
    empty_room   — no person or significant object detected
    objects_only — objects present but no human

The module operates in one of two modes, selected automatically:

    TRAINED mode  : loads models/refocus_vision.onnx, the output of
                    train/train_vision.py. Inputs are 96×96 grayscale
                    frames, identical to the ESP32 TFLite model.

    FALLBACK mode : wraps the existing MobileNet SSD. Detections of
                    class 'person' map to real_human confidence;
                    other classes map to objects_only; no detections
                    map to empty_room. Confidence is derived from the
                    SSD score. This mode requires no re-training and
                    works immediately.

The public API is identical in both modes — callers never need to know
which mode is active.
"""

import cv2
import numpy as np
import os
import time
from config import VISION_CONFIG, COLORS


class VisionDetector:
    """
    3-class Re:Focus vision detector.

    Usage:
        detector = VisionDetector()
        frame_annotated, scores = detector.detect(frame)
        # scores: {'real_human': 0.88, 'empty_room': 0.05, 'objects_only': 0.07}
        # real_human score is the primary input to APVF.
    """

    def __init__(self):
        self._mode = 'fallback'
        self._net = None
        self._onnx_net = None
        self._class_names = VISION_CONFIG['classes']

        # Running statistics
        self._total_inferences = 0
        self._last_scores: dict = {'real_human': 0.0, 'empty_room': 1.0, 'objects_only': 0.0}
        self._last_latency_ms: float = 0.0

        self._init_models()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_models(self) -> None:
        """Load the best available model."""
        trained_path = VISION_CONFIG['trained_model_path']
        if os.path.exists(trained_path):
            try:
                self._onnx_net = cv2.dnn.readNetFromONNX(trained_path)
                self._mode = 'trained'
                print(f"[Vision] Trained Re:Focus model loaded ({trained_path})")
                return
            except Exception as e:
                print(f"[Vision] Could not load trained model ({e}), falling back to SSD.")

        # Fallback: load MobileNet SSD
        weights = os.path.join(
            VISION_CONFIG['ssd_model_path'],
            VISION_CONFIG['ssd_weights_file']
        )
        config = os.path.join(
            VISION_CONFIG['ssd_model_path'],
            VISION_CONFIG['ssd_config_file']
        )
        if os.path.exists(weights) and os.path.exists(config):
            try:
                self._net = cv2.dnn.readNetFromTensorflow(weights, config)
                self._mode = 'fallback'
                print("[Vision] SSD fallback model loaded.")
            except Exception as e:
                print(f"[Vision] SSD model load failed ({e}). Vision scores will be 0.")
                self._mode = 'none'
        else:
            print("[Vision] No model files found. Vision scores will be 0.")
            self._mode = 'none'

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def last_scores(self) -> dict:
        return dict(self._last_scores)

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Run inference on a single frame.

        Args:
            frame: BGR frame from cv2.VideoCapture

        Returns:
            (annotated_frame, scores)
            scores keys: 'real_human', 'empty_room', 'objects_only'
        """
        t0 = time.perf_counter()

        if self._mode == 'trained':
            frame_out, scores = self._detect_trained(frame)
        elif self._mode == 'fallback':
            frame_out, scores = self._detect_fallback(frame)
        else:
            frame_out = frame.copy()
            scores = {'real_human': 0.0, 'empty_room': 1.0, 'objects_only': 0.0}

        self._last_latency_ms = (time.perf_counter() - t0) * 1000
        self._last_scores = scores
        self._total_inferences += 1

        return frame_out, scores

    def get_total_inferences(self) -> int:
        return self._total_inferences

    # ------------------------------------------------------------------
    # Trained model path (96×96 grayscale → 3 softmax scores)
    # ------------------------------------------------------------------

    def _detect_trained(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        h, w = frame.shape[:2]
        size = VISION_CONFIG['input_size']

        # Preprocess: resize → grayscale → normalise
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (size, size))
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0 / 255.0,
            size=(size, size),
            swapRB=False,
            crop=False,
        )
        self._onnx_net.setInput(blob)
        output = self._onnx_net.forward()               # shape: (1, 3)
        softmax = self._softmax(output[0])

        scores = {
            'real_human':   float(softmax[0]),
            'empty_room':   float(softmax[1]),
            'objects_only': float(softmax[2]),
        }

        frame_out = self._annotate_trained(frame.copy(), scores)
        return frame_out, scores

    # ------------------------------------------------------------------
    # Fallback SSD path
    # ------------------------------------------------------------------

    # COCO class index 1 = person
    _PERSON_CLASS_ID = 1

    def _detect_fallback(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        h, w = frame.shape[:2]
        input_size = VISION_CONFIG['ssd_input_size']
        conf_threshold = VISION_CONFIG['ssd_confidence_threshold']
        nms_threshold = VISION_CONFIG['ssd_nms_threshold']

        blob = cv2.dnn.blobFromImage(
            frame,
            size=(input_size, input_size),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        outputs = self._net.forward()

        person_conf_max = 0.0
        object_conf_max = 0.0
        person_boxes = []
        person_confs = []
        object_boxes = []

        for detection in outputs[0, 0, :, :]:
            confidence = float(detection[2])
            if confidence < conf_threshold:
                continue
            class_id = int(detection[1])
            cx = int(detection[3] * w)
            cy = int(detection[4] * h)
            bw = int(detection[5] * w)
            bh = int(detection[6] * h)
            x = int(cx - bw / 2)
            y = int(cy - bh / 2)

            if class_id == self._PERSON_CLASS_ID:
                person_conf_max = max(person_conf_max, confidence)
                person_boxes.append([x, y, bw, bh])
                person_confs.append(confidence)
            else:
                object_conf_max = max(object_conf_max, confidence)
                object_boxes.append((x, y, bw, bh, confidence))

        # Apply NMS on person detections
        person_indices = []
        if person_boxes:
            person_indices = cv2.dnn.NMSBoxes(
                person_boxes, person_confs,
                conf_threshold, nms_threshold,
            )
            if len(person_indices) > 0:
                person_indices = person_indices.flatten()

        # Map to 3-class scores
        if len(person_indices) > 0:
            # Real human present — confidence = highest person score
            real_human = float(person_conf_max)
            empty_room = 0.0
            objects_only = max(0.0, object_conf_max * (1.0 - real_human))
        elif object_boxes:
            # Objects but no person
            real_human = 0.0
            objects_only = float(object_conf_max)
            empty_room = 1.0 - objects_only
        else:
            real_human = 0.0
            objects_only = 0.0
            empty_room = 1.0

        scores = {
            'real_human':   round(real_human, 4),
            'empty_room':   round(empty_room, 4),
            'objects_only': round(objects_only, 4),
        }

        frame_out = self._annotate_fallback(
            frame.copy(), person_boxes, person_confs,
            person_indices, object_boxes, scores,
        )
        return frame_out, scores

    # ------------------------------------------------------------------
    # Annotation helpers
    # ------------------------------------------------------------------

    def _annotate_trained(self, frame: np.ndarray, scores: dict) -> np.ndarray:
        label = max(scores, key=scores.get)
        conf  = scores[label]
        display = f"{label.replace('_', ' ').title()}: {conf:.0%}"
        cv2.putText(
            frame, display, (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            COLORS['vision_box'], 2, cv2.LINE_AA,
        )
        return frame

    def _annotate_fallback(
        self,
        frame: np.ndarray,
        person_boxes: list,
        person_confs: list,
        person_indices,
        object_boxes: list,
        scores: dict,
    ) -> np.ndarray:
        # Draw person boxes
        if len(person_indices) > 0:
            for i in person_indices:
                x, y, bw, bh = person_boxes[i]
                cv2.rectangle(
                    frame, (x, y), (x + bw, y + bh),
                    COLORS['vision_box'], 2,
                )
                label = f"Real Human {person_confs[i]:.0%}"
                (lw, lh), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    frame,
                    (x, y - lh - 8), (x + lw + 4, y),
                    COLORS['vision_label_bg'], -1,
                )
                cv2.putText(
                    frame, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COLORS['vision_box'], 1, cv2.LINE_AA,
                )

        # Draw object boxes (dimmer, secondary)
        for (x, y, bw, bh, conf) in object_boxes:
            cv2.rectangle(
                frame, (x, y), (x + bw, y + bh),
                (80, 130, 80), 1,
            )

        return frame

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / e.sum()
