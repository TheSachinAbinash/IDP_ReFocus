#!/usr/bin/env python3
"""
Re:Focus — PC Simulator

Python simulation layer for the Re:Focus wearable hallucination
detection device. Mirrors the logic of the ESP32 C++ firmware,
running on a PC with a webcam and microphone.

Controls:
    R — Trigger Reality Check (mirrors the hardware button)
    C — Correct the last result (negative reward → APVF recalibration)
    Q — Quit

For training improved vision/audio models, see:
    train/train_vision.py
    train/train_audio.py

Author : Re:Focus Team — Sachin Abinash, Gurunath M, Abishek N, Vikash Raaj S
Version: 3.0 (Re:Focus aligned)
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reality_detector import RealityDetector


def check_dependencies() -> bool:
    missing = []
    for pkg, import_name in [
        ('opencv-python', 'cv2'),
        ('numpy',         'numpy'),
        ('sounddevice',   'sounddevice'),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"✗ Missing dependencies: {', '.join(missing)}")
        print("Install with:  pip install " + " ".join(missing))
        return False

    print("✓ Core dependencies found")

    # Optional: check for sounddevice audio devices
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_devs = [d for d in devices if d['max_input_channels'] > 0]
        print(f"✓ Audio: {len(input_devs)} input device(s) found")
    except Exception as e:
        print(f"⚠ Audio check failed ({e}) — audio will be disabled")

    return True


def print_banner() -> None:
    print("=" * 60)
    print("  Re:Focus — Reality Detection Simulator v3.0")
    print("=" * 60)
    print("  Wearable Hallucination Detection Device")
    print("  Sri Sairam Engineering College | 2025")
    print("-" * 60)
    print("  R  —  Trigger Reality Check")
    print("  C  —  Correct last result (trains APVF)")
    print("  Q  —  Quit")
    print("=" * 60)


def main() -> int:
    print_banner()

    if not check_dependencies():
        return 1

    # Create required directories
    os.makedirs('sessions', exist_ok=True)
    os.makedirs('models',   exist_ok=True)

    detector = RealityDetector()
    try:
        detector.run()
    except KeyboardInterrupt:
        print("\nShutdown by user.")
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
