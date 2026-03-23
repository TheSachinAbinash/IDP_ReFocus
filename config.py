"""
Re:Focus — Configuration
PC Simulator layer for the Re:Focus wearable hallucination detection device.

All parameter names mirror the ESP32 firmware constants where applicable,
so this file doubles as a reference for hardware-software parity.
"""

# ---------------------------------------------------------------------------
# Video capture
# ---------------------------------------------------------------------------
VIDEO_CONFIG = {
    'width': 1280,
    'height': 720,
    'fps': 30,
    'process_width': 640,
    'process_height': 480,
    # How often (seconds) to run a background vision inference pass.
    # Mirrors the ESP32 frame-capture cadence under FreeRTOS.
    'inference_interval': 0.5,
}

# ---------------------------------------------------------------------------
# Audio capture
# Samplerate matches the ESP32 ADC / INMP441 pipeline: 16 kHz mono.
# ---------------------------------------------------------------------------
AUDIO_CONFIG = {
    'channels': 1,
    'samplerate': 16000,          # Must be 16 kHz — matches MFCC pipeline
    'blocksize': 16000,           # 1-second window, same as Edge Impulse export
    'update_interval': 0.05,      # Polling cadence (seconds)
    # MFCC parameters — must match Edge Impulse DSP block settings
    'n_mfcc': 13,
    'n_fft': 512,
    'hop_length': 160,            # 10 ms hop at 16 kHz
    'win_length': 400,            # 25 ms frame at 16 kHz
    # Heuristic thresholds (used when no trained model is loaded)
    'silence_energy_threshold': 0.002,
    'speech_zcr_low': 0.02,
    'speech_zcr_high': 0.25,
    'speech_centroid_low': 300,
    'speech_centroid_high': 3400,
}

# ---------------------------------------------------------------------------
# Vision model
# Two modes:
#   trained  — loads models/refocus_vision.onnx (output of train_vision.py)
#   fallback — post-processes existing SSD detections into 3 Re:Focus classes
# ---------------------------------------------------------------------------
VISION_CONFIG = {
    # Fallback SSD model (shipped with the old code)
    'ssd_model_path': 'models/',
    'ssd_config_file': 'ssd_mobilenet_v2_coco.pbtxt',
    'ssd_weights_file': 'frozen_inference_graph.pb',
    'ssd_input_size': 300,
    'ssd_confidence_threshold': 0.45,
    'ssd_nms_threshold': 0.4,

    # Trained Re:Focus model (produced by train/train_vision.py)
    'trained_model_path': 'models/refocus_vision.onnx',

    # Re:Focus 3-class labels (must match training order)
    'classes': ['real_human', 'empty_room', 'objects_only'],

    # Inference input size for the fine-tuned model
    'input_size': 96,             # Matches ESP32 TFLite model: 96×96 grayscale
}

# ---------------------------------------------------------------------------
# Audio model
# Trained model produced by train/train_audio.py
# ---------------------------------------------------------------------------
AUDIO_MODEL_CONFIG = {
    'model_path': 'models/refocus_audio.pkl',
    # Label order must match training
    'classes': ['speech', 'noise', 'silence'],
}

# ---------------------------------------------------------------------------
# APVF — Adaptive Perceptual Verification Framework
# These values are identical to the ESP32 firmware constants.
# ---------------------------------------------------------------------------
APVF_CONFIG = {
    'vision_weight': 0.60,        # Visual branch weight
    'audio_weight': 0.40,         # Audio branch weight
    'initial_threshold': 0.80,    # Starting decision threshold
    'threshold_min': 0.65,        # Lower bound on adaptive threshold
    'threshold_max': 0.92,        # Upper bound on adaptive threshold
    'veto_threshold': 0.25,       # Cross-modal veto: below this → force 0.0
    'recalibrate_every': 10,      # Recalibrate threshold every N sessions
    'correction_weight': 0.15,    # Scaling factor for threshold adjustment
    # Path for persisting threshold + history across restarts
    # Mirrors SPIFFS on the ESP32.
    'state_path': 'sessions/apvf_state.json',
}

# ---------------------------------------------------------------------------
# Session logging
# Mirrors the SPIFFS session delta format on the ESP32.
# ---------------------------------------------------------------------------
SESSION_CONFIG = {
    'log_path': 'sessions/session_log.json',
    'max_entries': 500,           # Rotate log after this many entries
}

# ---------------------------------------------------------------------------
# Motion detection (secondary / supporting signal)
# ---------------------------------------------------------------------------
MOTION_CONFIG = {
    'history': 500,
    'var_threshold': 16,
    'kernel_size': (3, 3),
    'min_contour_area': 1000,
}

# ---------------------------------------------------------------------------
# Reality Check trigger behaviour
# ---------------------------------------------------------------------------
REALITY_CHECK_CONFIG = {
    'result_display_duration': 3.0,   # Seconds to show REAL/NOT REAL result
    'low_confidence_band': (0.40, 0.65),  # Combined score range → LOW CONFIDENCE flag
}

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
UI_CONFIG = {
    'window_name': 'Re:Focus — Reality Detection Simulator',
    'overlay_alpha': 0.85,
    'title': 'Re:Focus',
    'subtitle': 'Hallucination Detection Simulator',
}

# ---------------------------------------------------------------------------
# Colors — BGR format for OpenCV
# ---------------------------------------------------------------------------
COLORS = {
    # Vision branch
    'vision_box': (50, 220, 50),          # Green bounding box
    'vision_label_bg': (20, 80, 20),

    # Motion overlay
    'motion_box': (0, 165, 255),          # Orange

    # REAL result
    'real_bg': (20, 60, 20),
    'real_border': (50, 220, 50),
    'real_text': (80, 255, 80),

    # NOT REAL result
    'not_real_bg': (20, 20, 60),
    'not_real_border': (50, 50, 220),
    'not_real_text': (100, 100, 255),

    # LOW CONFIDENCE
    'low_conf_bg': (20, 50, 60),
    'low_conf_border': (0, 200, 200),
    'low_conf_text': (0, 220, 220),

    # UI chrome
    'panel_bg': (18, 18, 18),
    'panel_border': (60, 60, 60),
    'text_primary': (220, 220, 220),
    'text_secondary': (140, 140, 140),
    'text_muted': (80, 80, 80),

    # Confidence bars
    'bar_bg': (40, 40, 40),
    'bar_vision': (50, 180, 50),
    'bar_audio': (180, 80, 220),
    'bar_combined': (0, 200, 200),
    'bar_threshold': (80, 80, 220),

    # Title
    'title_accent': (0, 200, 200),
}
