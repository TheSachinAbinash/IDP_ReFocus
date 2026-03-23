"""
Re:Focus — Audio Classifier Training Pipeline
train/train_audio.py

Trains a 3-class audio classifier on MFCC features:
    0 — speech    (human voice present)
    1 — noise     (non-speech environmental sound)
    2 — silence   (below energy threshold)

Output: models/refocus_audio.pkl (sklearn pipeline)
The .pkl file is loaded by AudioClassifier in trained mode.

Training data directory layout:
    data/audio/
        speech/    ← 1-second WAV clips of human speech (16 kHz mono)
        noise/     ← 1-second WAV clips of background noise
        silence/   ← 1-second WAV clips of near-silence

Recommended dataset sizes (from Re:Focus IDP Final Report):
    speech  : ~800  clips
    noise   : ~700  clips
    silence : ~500  clips

Sources:
    - Mozilla Common Voice (speech)
    - ESC-50 environmental sounds (noise)
    - Edge Impulse Data Forwarder (custom captures)

Usage:
    python train/train_audio.py \
        --data_dir data/audio \
        --output models/refocus_audio.pkl

Audio augmentation applied during training:
    - Time shift ±100 ms
    - Background noise overlay (SNR 10–20 dB)
    - Pitch shift ±2 semitones (via resampling approximation)
"""

import argparse
import os
import sys
import pickle
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Re:Focus 3-class audio classifier"
    )
    parser.add_argument('--data_dir', default='data/audio',
                        help='Root dir with class subdirectories')
    parser.add_argument('--output',   default='models/refocus_audio.pkl',
                        help='Output path for sklearn pipeline')
    parser.add_argument('--sr',       type=int, default=16000,
                        help='Target samplerate (must be 16000)')
    parser.add_argument('--augment',  action='store_true', default=True,
                        help='Apply data augmentation')
    parser.add_argument('--seed',     type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Feature extraction (identical to AudioClassifier._extract_mfcc)
# ---------------------------------------------------------------------------

def extract_mfcc(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract 13-coefficient mean MFCC feature vector.
    Must be bit-for-bit identical to AudioClassifier._extract_mfcc().
    """
    from audio_classifier import AudioClassifier
    # Instantiate just to access the MFCC method (no audio capture started)
    clf = AudioClassifier.__new__(AudioClassifier)
    clf._recording = False
    clf._model = None
    clf._mode = 'heuristic'
    clf._latest_scores = {}
    clf._latest_volume = 0.0
    clf._detection_count = 0
    return clf._extract_mfcc(audio, sr)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset(data_dir: str, sr: int, augment: bool, seed: int):
    """
    Load all WAV files, extract MFCC features, return (X, y).
    """
    try:
        import soundfile as sf
    except ImportError:
        try:
            import scipy.io.wavfile as wavfile
            sf = None
        except ImportError:
            print("Install soundfile or scipy: pip install soundfile")
            sys.exit(1)

    CLASS_NAMES = ['speech', 'noise', 'silence']
    X, y = [], []
    rng = np.random.default_rng(seed)

    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"⚠ Missing directory: {class_dir}")
            continue

        files = [f for f in os.listdir(class_dir) if f.endswith(('.wav', '.WAV'))]
        print(f"  {class_name}: {len(files)} files")

        for fname in files:
            fpath = os.path.join(class_dir, fname)
            try:
                if sf is not None:
                    audio, file_sr = sf.read(fpath, dtype='float32')
                else:
                    file_sr, audio = wavfile.read(fpath)
                    audio = audio.astype(np.float32)
                    if audio.max() > 1.0:
                        audio /= 32768.0

                # Resample if necessary (simple nearest-neighbour)
                if file_sr != sr:
                    n_out = int(len(audio) * sr / file_sr)
                    audio = np.interp(
                        np.linspace(0, len(audio) - 1, n_out),
                        np.arange(len(audio)),
                        audio,
                    )

                # Ensure mono
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)

                # Pad/trim to exactly 1 second
                target_len = sr
                if len(audio) < target_len:
                    audio = np.pad(audio, (0, target_len - len(audio)))
                else:
                    audio = audio[:target_len]

                # Extract base features
                feat = extract_mfcc(audio, sr)
                X.append(feat)
                y.append(label)

                # Augmentation
                if augment:
                    for aug_audio in _augment(audio, sr, rng, class_name):
                        feat_aug = extract_mfcc(aug_audio, sr)
                        X.append(feat_aug)
                        y.append(label)

            except Exception as e:
                print(f"  ⚠ Could not process {fname}: {e}")

    return np.array(X), np.array(y), CLASS_NAMES


def _augment(audio: np.ndarray, sr: int, rng, class_name: str) -> list:
    """
    Generate augmented variants. Returns a list of augmented audio arrays.
    """
    augmented = []

    # Time shift ±100 ms
    shift = int(rng.integers(-sr // 10, sr // 10))
    shifted = np.roll(audio, shift)
    augmented.append(shifted)

    # Noise overlay (skip for silence class)
    if class_name != 'silence':
        noise_level = rng.uniform(0.002, 0.008)
        noisy = audio + rng.standard_normal(len(audio)) * noise_level
        augmented.append(noisy.astype(np.float32))

    # Pitch shift approximation: slight resampling
    speed = rng.choice([0.95, 1.05])
    n_out = int(len(audio) / speed)
    pitched = np.interp(
        np.linspace(0, len(audio) - 1, n_out),
        np.arange(len(audio)),
        audio,
    )
    # Trim/pad back to original length
    if len(pitched) > len(audio):
        pitched = pitched[:len(audio)]
    else:
        pitched = np.pad(pitched, (0, len(audio) - len(pitched)))
    augmented.append(pitched.astype(np.float32))

    return augmented


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    try:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.model_selection import train_test_split, cross_val_score
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError:
        print("scikit-learn not installed: pip install scikit-learn")
        sys.exit(1)

    # Adjust sys.path so audio_classifier can be imported from project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    print("=" * 60)
    print("Re:Focus Audio Classifier Training")
    print("=" * 60)

    # Load dataset
    print(f"\nLoading dataset from {args.data_dir} ...")
    X, y, class_names = load_dataset(args.data_dir, args.sr, args.augment, args.seed)

    if len(X) == 0:
        print("\n✗ No audio files found. Ensure data_dir layout is:")
        print("    data/audio/speech/  data/audio/noise/  data/audio/silence/")
        sys.exit(1)

    print(f"\nTotal samples : {len(X)}")
    for i, name in enumerate(class_names):
        count = np.sum(y == i)
        print(f"  {name:12s}: {count}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        stratify=y,
        random_state=args.seed,
    )

    # Pipeline: StandardScaler + GradientBoosting
    # GradientBoosting chosen for compact model size and good accuracy
    # on small MFCC feature vectors (13 coefficients).
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=args.seed,
        )),
    ])

    print("\nTraining...")
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=class_names))
    print("--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    test_acc = (y_pred == y_test).mean()
    print(f"\nTest accuracy: {test_acc:.1%}  (target ≥88%)")

    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"\n✓ Model saved to {args.output}")
    print("  Restart the simulator to load the trained model automatically.")


if __name__ == '__main__':
    main()
