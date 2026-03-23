"""
Re:Focus — Audio Dataset Preparation
-------------------------------------
Builds the data/audio/ directory structure required by train/train_audio.py:

    data/audio/
        speech/     ~800 clips   (from Mozilla Common Voice via Hugging Face)
        noise/      ~700 clips   (from ESC-50)
        silence/    ~500 clips   (programmatically generated)

All output clips are: 1 second · 16 kHz · mono · WAV · float32 normalised.

Usage:
    python prepare_audio_data.py --esc50_dir path/to/ESC-50-master

Requirements:
    pip install numpy soundfile datasets tqdm
    (ffmpeg must be on PATH for Common Voice MP3 decoding)
"""

import argparse
import os
import sys
import csv
import struct
import wave
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TARGET_SR      = 16000      # Must match AUDIO_CONFIG samplerate
CLIP_DURATION  = 1          # seconds
CLIP_SAMPLES   = TARGET_SR * CLIP_DURATION

N_SPEECH       = 800
N_NOISE        = 700
N_SILENCE      = 500

OUTPUT_ROOT    = Path("data/audio")
SPEECH_DIR     = OUTPUT_ROOT / "speech"
NOISE_DIR      = OUTPUT_ROOT / "noise"
SILENCE_DIR    = OUTPUT_ROOT / "silence"


# ---------------------------------------------------------------------------
# WAV I/O (no librosa/scipy dependency)
# ---------------------------------------------------------------------------

def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file. Returns (float32 mono array, samplerate)."""
    with wave.open(str(path), 'rb') as f:
        n_channels = f.getnchannels()
        sampwidth  = f.getsampwidth()
        sr         = f.getframerate()
        n_frames   = f.getnframes()
        raw        = f.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    # Mix down to mono
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return data, sr


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write a float32 mono array as a 16-bit WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Linear interpolation resample. Good enough for feature extraction."""
    if orig_sr == target_sr:
        return audio
    n_out = int(len(audio) * target_sr / orig_sr)
    x_old = np.linspace(0, len(audio) - 1, len(audio))
    x_new = np.linspace(0, len(audio) - 1, n_out)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def pad_or_trim(audio: np.ndarray, target_len: int) -> np.ndarray:
    if len(audio) >= target_len:
        return audio[:target_len]
    return np.pad(audio, (0, target_len - len(audio)))


def normalise(audio: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        return audio / peak * 0.9
    return audio


# ---------------------------------------------------------------------------
# Stage 1 — ESC-50 → noise/
# ---------------------------------------------------------------------------

def process_esc50(esc50_dir: Path, n_clips: int) -> None:
    print(f"\n[ESC-50] Processing → {NOISE_DIR}")
    audio_dir = esc50_dir / "audio"
    meta_csv  = esc50_dir / "meta" / "esc50.csv"

    if not audio_dir.exists():
        print(f"  ERROR: {audio_dir} not found. Check --esc50_dir path.")
        sys.exit(1)

    # Read metadata to get all filenames
    filenames = []
    if meta_csv.exists():
        with open(meta_csv, newline='') as f:
            reader = csv.DictReader(f)
            filenames = [row['filename'] for row in reader]
        print(f"  Found {len(filenames)} clips via esc50.csv")
    else:
        filenames = [p.name for p in audio_dir.glob("*.wav")]
        print(f"  No esc50.csv found — using {len(filenames)} WAV files directly")

    random.shuffle(filenames)

    saved = 0
    for fname in filenames:
        if saved >= n_clips:
            break

        wav_path = audio_dir / fname
        if not wav_path.exists():
            continue

        try:
            audio, sr = read_wav(wav_path)
        except Exception as e:
            print(f"  SKIP {fname}: {e}")
            continue

        # Resample to 16kHz
        audio = resample_linear(audio, sr, TARGET_SR)

        # Split 5-second clip into up to 5 one-second segments
        n_segments = len(audio) // CLIP_SAMPLES
        for i in range(min(n_segments, 3)):   # max 3 segments per source clip
            if saved >= n_clips:
                break
            segment = audio[i * CLIP_SAMPLES : (i + 1) * CLIP_SAMPLES]
            segment = pad_or_trim(segment, CLIP_SAMPLES)
            rms = float(np.sqrt(np.mean(segment ** 2)))
            # Skip near-silent segments (those belong in silence class)
            if rms < 0.005:
                continue
            segment = normalise(segment)
            out_path = NOISE_DIR / f"esc50_{fname.replace('.wav', '')}_{i}.wav"
            write_wav(out_path, segment, TARGET_SR)
            saved += 1

    print(f"  Saved {saved} noise clips.")


# ---------------------------------------------------------------------------
# Stage 2 — Google Speech Commands (local folder) → speech/
#
# Download once from:
#   http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
# Extract to any folder. Pass that folder as --speech_dir.
#
# Layout inside the archive (flat subfolders, one per word):
#   speech_commands_v0.02/
#       yes/   no/   stop/   go/   up/   down/   ...
#       _background_noise_/   (skipped)
#       _silence_/            (skipped)
#
# Every WAV is already 1 second · 16 kHz · mono — no conversion needed.
# ---------------------------------------------------------------------------

# Subfolders to skip — not speech
_SC_SKIP = {"_background_noise_", "_silence_", "LICENSE", "README.md"}


def process_speech_commands(speech_dir: Path, n_clips: int) -> None:
    print(f"\n[Speech Commands] Processing {speech_dir} → {SPEECH_DIR}")

    if not speech_dir.exists():
        print(f"  ERROR: Directory not found: {speech_dir}")
        print("  Download from: http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz")
        sys.exit(1)

    # Collect all WAV files from word subfolders
    all_wavs = []
    for subfolder in sorted(speech_dir.iterdir()):
        if not subfolder.is_dir():
            continue
        if subfolder.name in _SC_SKIP or subfolder.name.startswith("_"):
            continue
        wavs = list(subfolder.glob("*.wav"))
        all_wavs.extend(wavs)

    if not all_wavs:
        print(f"  ERROR: No WAV files found in subfolders of {speech_dir}")
        print("  Make sure you extracted the archive and the word folders are visible.")
        sys.exit(1)

    print(f"  Found {len(all_wavs)} WAV files across {sum(1 for d in speech_dir.iterdir() if d.is_dir() and d.name not in _SC_SKIP)} word classes")

    random.shuffle(all_wavs)

    saved  = 0
    errors = 0

    for wav_path in all_wavs:
        if saved >= n_clips:
            break
        try:
            audio, sr = read_wav(wav_path)
            audio = resample_linear(audio, sr, TARGET_SR)
            segment = pad_or_trim(audio, CLIP_SAMPLES)

            rms = float(np.sqrt(np.mean(segment ** 2)))
            if rms < 0.003:
                continue   # skip near-silent clips

            segment = normalise(segment)
            out_path = SPEECH_DIR / f"speech_{saved:05d}.wav"
            write_wav(out_path, segment, TARGET_SR)
            saved += 1

            if saved % 100 == 0:
                print(f"    {saved}/{n_clips} speech clips saved...")

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  SKIP {wav_path.name}: {e}")

    print(f"  Saved {saved} speech clips  ({errors} skipped).")
    if saved < n_clips * 0.8:
        print(f"  WARNING: Only got {saved}/{n_clips} clips.")
        print("  You may not have enough word subfolders — check the extracted archive.")


# ---------------------------------------------------------------------------
# Stage 3 — Programmatic silence generation
# ---------------------------------------------------------------------------

def generate_silence(n_clips: int) -> None:
    print(f"\n[Silence] Generating {n_clips} silence clips → {SILENCE_DIR}")

    rng = np.random.default_rng(42)
    saved = 0

    for i in range(n_clips):
        # Mix of pure silence and very low ambient noise
        # This teaches the classifier what "no signal" looks like
        noise_type = i % 4

        if noise_type == 0:
            # Pure silence
            audio = np.zeros(CLIP_SAMPLES, dtype=np.float32)

        elif noise_type == 1:
            # Very low Gaussian noise (electronic floor noise)
            audio = rng.standard_normal(CLIP_SAMPLES).astype(np.float32) * 0.001

        elif noise_type == 2:
            # Low-frequency hum (simulates power line interference)
            t = np.linspace(0, 1, CLIP_SAMPLES)
            audio = (
                np.sin(2 * np.pi * 50 * t) * 0.003 +
                rng.standard_normal(CLIP_SAMPLES) * 0.0005
            ).astype(np.float32)

        else:
            # Very faint broadband noise
            audio = rng.standard_normal(CLIP_SAMPLES).astype(np.float32) * 0.003

        out_path = SILENCE_DIR / f"silence_{i:05d}.wav"
        write_wav(out_path, audio, TARGET_SR)
        saved += 1

    print(f"  Saved {saved} silence clips.")


# ---------------------------------------------------------------------------
# Stage 4 — Handle manual speech directory (--speech_dir flag)
# ---------------------------------------------------------------------------

def process_manual_speech(speech_dir: Path, n_clips: int) -> None:
    """
    Convert MP3s from a manually downloaded Common Voice clips/ folder.
    Requires ffmpeg on PATH.
    """
    print(f"\n[Speech] Processing manual clips from {speech_dir} → {SPEECH_DIR}")

    if shutil.which("ffmpeg") is None:
        print("  ERROR: ffmpeg not found. Install it and add to PATH.")
        sys.exit(1)

    mp3_files = list(speech_dir.glob("*.mp3"))
    if not mp3_files:
        mp3_files = list(speech_dir.glob("*.wav"))
    if not mp3_files:
        print(f"  ERROR: No MP3 or WAV files found in {speech_dir}")
        sys.exit(1)

    random.shuffle(mp3_files)
    print(f"  Found {len(mp3_files)} source files")

    saved = 0
    with tempfile.TemporaryDirectory() as tmp:
        for src in mp3_files:
            if saved >= n_clips:
                break
            tmp_wav = Path(tmp) / "tmp.wav"
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(src),
                     "-ac", "1", "-ar", str(TARGET_SR),
                     str(tmp_wav)],
                    capture_output=True, check=True
                )
                audio, sr = read_wav(tmp_wav)
                audio = resample_linear(audio, sr, TARGET_SR)
                segment = pad_or_trim(audio, CLIP_SAMPLES)
                rms = float(np.sqrt(np.mean(segment ** 2)))
                if rms < 0.005:
                    continue
                segment = normalise(segment)
                out_path = SPEECH_DIR / f"speech_{saved:05d}.wav"
                write_wav(out_path, segment, TARGET_SR)
                saved += 1
            except Exception as e:
                print(f"  SKIP {src.name}: {e}")

    print(f"  Saved {saved} speech clips.")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary() -> None:
    print("\n" + "=" * 55)
    print("Dataset preparation complete")
    print("=" * 55)
    for cls, d in [("speech", SPEECH_DIR), ("noise", NOISE_DIR), ("silence", SILENCE_DIR)]:
        count = len(list(d.glob("*.wav"))) if d.exists() else 0
        status = "OK" if count > 50 else "LOW - may affect accuracy"
        print(f"  {cls:10s}: {count:4d} clips   [{status}]")
    print()
    print("Next step:")
    print("  python train/train_audio.py --data_dir data/audio")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Prepare Re:Focus audio training data")
    p.add_argument("--esc50_dir",    required=True,
                   help="Path to unzipped ESC-50-master folder")
    p.add_argument("--speech_dir",   default=None,
                   help="Path to extracted speech_commands_v0.02 folder "
                        "(download from tensorflow.org/data/speech_commands_v0.02.tar.gz)")
    p.add_argument("--skip_noise",   action="store_true",
                   help="Skip ESC-50 noise stage (if already done)")
    p.add_argument("--skip_silence", action="store_true",
                   help="Skip silence generation stage (if already done)")
    p.add_argument("--skip_speech",  action="store_true",
                   help="Skip speech stage entirely")
    p.add_argument("--n_speech",     type=int, default=N_SPEECH)
    p.add_argument("--n_noise",      type=int, default=N_NOISE)
    p.add_argument("--n_silence",    type=int, default=N_SILENCE)
    p.add_argument("--seed",         type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    print("=" * 55)
    print("Re:Focus — Audio Dataset Preparation")
    print("=" * 55)
    print(f"  Target : {args.n_speech} speech · {args.n_noise} noise · {args.n_silence} silence")
    print(f"  Output : {OUTPUT_ROOT.resolve()}")

    # Create output dirs
    for d in [SPEECH_DIR, NOISE_DIR, SILENCE_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Stage 1: noise from ESC-50
    if not args.skip_noise:
        process_esc50(Path(args.esc50_dir), args.n_noise)
    else:
        print("\n[ESC-50] Skipped.")

    # Stage 2: speech from local Speech Commands folder
    if not args.skip_speech:
        if args.speech_dir:
            process_speech_commands(Path(args.speech_dir), args.n_speech)
        else:
            print("\n[Speech] No --speech_dir provided.")
            print("  Download: http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz")
            print("  Then re-run with: --speech_dir path/to/speech_commands_v0.02")
    else:
        print("\n[Speech] Skipped.")

    # Stage 3: silence
    if not args.skip_silence:
        generate_silence(args.n_silence)
    else:
        print("\n[Silence] Skipped.")

    print_summary()


if __name__ == "__main__":
    main()
