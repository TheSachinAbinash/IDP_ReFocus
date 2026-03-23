# Re:Focus — PC Simulator

Python simulation layer for the **Re:Focus** wearable hallucination detection device.

Re:Focus is a wearable assistive medical device for individuals with schizophrenia that
verifies in real time whether a perceived stimulus — a voice, a figure, a sound — is real
or a hallucination. The device runs on an ESP32 dual-core MCU with TensorFlow Lite and
Edge Impulse inference. This Python simulator replicates the same detection logic on a PC
using a webcam and microphone.

> **This is a PC simulation layer, not the device firmware.**
> The authoritative C++ firmware runs on the ESP32 hardware. This simulator exists for
> demo, development, and APVF testing purposes.

---

## Project structure

```
refocus_simulator/
├── main.py               Entry point
├── config.py             All configuration (mirrors ESP32 firmware constants)
├── apvf_engine.py        Adaptive Perceptual Verification Framework (APVF)
├── session_logger.py     Session logging (mirrors SPIFFS delta format)
├── vision_detector.py    3-class vision: Real Human / Empty Room / Objects Only
├── audio_classifier.py   3-class audio: Speech / Noise / Silence (MFCC-based)
├── motion_detector.py    Motion detection (supporting signal)
├── reality_detector.py   Main coordinator — dual-mode (background + triggered)
├── ui_renderer.py        Re:Focus simulator UI
├── requirements.txt      Python dependencies
└── train/
    ├── train_vision.py   Fine-tune MobileNetV2 for 3-class Re:Focus output
    └── train_audio.py    Train sklearn MFCC classifier for 3-class audio
```

---

## Controls

| Key | Action |
|-----|--------|
| **R** | Trigger Reality Check (mirrors the hardware button press) |
| **C** | Correct the last result — sends a negative reward to the APVF engine |
| **Q** | Quit |

---

## Two operating modes

### Background mode (continuous)
Vision and audio run continuously. The live APVF confidence scores are displayed in the
side panel. No decision is issued, no session is logged. Mirrors the ESP32 idle state.

### Triggered mode (R key)
Snapshots the current vision + audio confidence, runs a formal APVF evaluation, displays
the **REAL / NOT REAL** decision card with confidence bar and latency, and logs the session.
Mirrors the GPIO button interrupt on the ESP32.

---

## APVF — Adaptive Perceptual Verification Framework

The APVF is the proprietary decision engine at the core of Re:Focus:

```
Combined = 0.60 × Vision + 0.40 × Audio
```

- If either branch score < **0.25**: cross-modal veto → Combined forced to 0.0
- If Combined ≥ adaptive threshold (default **0.80**): **REAL**
- If Combined in [0.40, 0.65): **LOW CONFIDENCE**
- Otherwise: **NOT REAL**

The threshold recalibrates every 10 sessions based on correction history (RL-inspired).
State is persisted to `sessions/apvf_state.json` across restarts.

---

## Vision model

The simulator operates in one of two vision modes (selected automatically at startup):

| Mode | Description |
|------|-------------|
| **Trained** | Loads `models/refocus_vision.onnx` — output of `train/train_vision.py`. 96×96 grayscale input, 3-class softmax. |
| **SSD fallback** | Wraps MobileNet SSD. `person` detections → `real_human` confidence; no detections → `empty_room`; other objects → `objects_only`. Works immediately without training. |

To switch to trained mode, run `train/train_vision.py` and copy the output to `models/`.

---

## Audio classifier

| Mode | Description |
|------|-------------|
| **Trained** | Loads `models/refocus_audio.pkl` — sklearn pipeline from `train/train_audio.py`. 13-coefficient MFCC features. |
| **Heuristic** | Estimates Speech/Noise/Silence from energy, spectral centroid, ZCR. Works immediately. |

---

## Installation

```bash
pip install -r requirements.txt
```

For Windows:
```bash
pip install msvc-runtime
```

### SSD fallback model files

If you want fallback vision mode, place these files in `models/`:
- `frozen_inference_graph.pb`
- `ssd_mobilenet_v2_coco.pbtxt`

Download: [TensorFlow detection model zoo](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf1_detection_zoo.md)

---

## Usage

```bash
python main.py
```

---

## Training improved models

### Vision model (requires TensorFlow + dataset)
```bash
# Layout: data/vision/real_human/  data/vision/empty_room/  data/vision/objects_only/
python train/train_vision.py --data_dir data/vision --epochs 25
# Output: models/refocus_vision.onnx
```

### Audio model (requires scikit-learn + dataset)
```bash
# Layout: data/audio/speech/  data/audio/noise/  data/audio/silence/
python train/train_audio.py --data_dir data/audio
# Output: models/refocus_audio.pkl
```

Dataset sources:
- Vision: [Open Images V7](https://storage.googleapis.com/openimages/web/index.html)
- Audio speech: [Mozilla Common Voice](https://commonvoice.mozilla.org/)
- Audio noise: [ESC-50](https://github.com/karoldvl/ESC-50)

---

## Session log format

Every triggered Reality Check is appended to `sessions/session_log.json`:

```json
{
  "ts": "2025-11-14T09:42:03.112Z",
  "vision": 0.88,
  "audio": 0.82,
  "combined": 0.856,
  "decision": "REAL",
  "threshold": 0.80,
  "veto": false,
  "latency_ms": 14.3,
  "corrected": null
}
```

This schema is identical to the SPIFFS session delta format on the ESP32 firmware,
so simulator logs and hardware logs can be directly compared.

---

## Hardware context

| Component | ESP32 device | PC simulator |
|-----------|-------------|--------------|
| Vision model | MobileNetV2 TFLite INT8, 96×96 | ONNX or SSD fallback |
| Audio model | Edge Impulse 1D CNN | sklearn GradientBoosting on MFCC |
| APVF engine | C++ on ESP32 | Python `apvf_engine.py` |
| Session log | SPIFFS JSON | `sessions/session_log.json` |
| Trigger | GPIO button interrupt | R key |
| Correction | Companion app | C key |
| Feedback | OLED + haptic + speaker | On-screen result card |

---

## Version history

- **v3.0** — Re:Focus aligned: APVF engine, 3-class models, session logging, dual-mode trigger
- **v2.0** — Modular architecture; face detection → object detection (MobileNet SSD)
- **v1.0** — Original monolithic implementation (MediaPipe face detection)

---

*Re:Focus | PC Simulator | Sri Sairam Engineering College | 2025*
