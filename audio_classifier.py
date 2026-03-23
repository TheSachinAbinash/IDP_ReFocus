"""
Re:Focus — Audio Classifier

Classifies a 1-second audio window (16 kHz mono) into one of three classes:
    speech   — human voice is present
    noise    — non-speech environmental sound
    silence  — below energy threshold

The Speech confidence score is the primary audio input to the APVF engine.

Two inference modes (selected automatically):

    TRAINED mode  : loads models/refocus_audio.pkl (sklearn pipeline produced
                    by train/train_audio.py). Input: 13-coefficient MFCC
                    feature vector — identical to the Edge Impulse DSP block.

    HEURISTIC mode: estimates class from energy, spectral centroid, and
                    zero-crossing rate. Works immediately with no training data.
                    Less accurate than the trained model but directionally correct.

Audio capture runs in a background thread. Callers read the latest result
via get_scores() — identical pattern to the old AudioDetector.get_current_sound_data().
"""

import threading
import queue
import time
import numpy as np
import pickle
import os
from typing import Optional
from config import AUDIO_CONFIG, AUDIO_MODEL_CONFIG


class AudioClassifier:
    """
    Real-time 3-class audio classifier.

    Usage:
        classifier = AudioClassifier()
        thread = classifier.start_listening()
        # ... in main loop:
        scores = classifier.get_scores()
        # scores: {'speech': 0.82, 'noise': 0.14, 'silence': 0.04}
    """

    def __init__(self):
        self._recording = True
        self._scores_queue: queue.Queue = queue.Queue(maxsize=5)
        self._model = None
        self._mode = 'heuristic'
        self._latest_scores: dict = {'speech': 0.0, 'noise': 0.0, 'silence': 1.0}
        self._latest_volume: float = 0.0
        self._detection_count: int = 0

        self._init_model()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        model_path = AUDIO_MODEL_CONFIG['model_path']
        if os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    self._model = pickle.load(f)
                self._mode = 'trained'
                print(f"[Audio] Trained model loaded ({model_path})")
                return
            except Exception as e:
                print(f"[Audio] Could not load trained model ({e}), using heuristic.")
        print("[Audio] Running in heuristic MFCC mode.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    def start_listening(self) -> threading.Thread:
        """Start the background audio capture/classification thread."""
        t = threading.Thread(target=self._listen_loop, daemon=True)
        t.start()
        return t

    def get_scores(self) -> Optional[dict]:
        """
        Return the most recent classification scores, or None if no data yet.

        Returns:
            dict with keys 'speech', 'noise', 'silence' each in [0.0, 1.0]
            or None if the queue is empty.
        """
        try:
            # Drain to latest
            latest = None
            while True:
                latest = self._scores_queue.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._latest_scores = latest
        return dict(self._latest_scores)

    def get_volume(self) -> float:
        return self._latest_volume

    def get_detection_count(self) -> int:
        return self._detection_count

    def stop(self) -> None:
        self._recording = False

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _listen_loop(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            print("[Audio] sounddevice not available — audio disabled.")
            return

        sr = AUDIO_CONFIG['samplerate']
        blocksize = AUDIO_CONFIG['blocksize']   # 1-second window

        try:
            with sd.InputStream(
                channels=AUDIO_CONFIG['channels'],
                samplerate=sr,
                blocksize=blocksize,
                dtype='float32',
            ) as stream:
                while self._recording:
                    audio_data, _ = stream.read(blocksize)
                    audio_mono = audio_data[:, 0] if audio_data.ndim > 1 else audio_data.flatten()

                    # Compute volume for display
                    self._latest_volume = float(np.sqrt(np.mean(audio_mono ** 2)))

                    # Classify
                    scores = self._classify(audio_mono, sr)

                    if scores['speech'] > 0.5:
                        self._detection_count += 1

                    # Push to queue (non-blocking, drop oldest if full)
                    if self._scores_queue.full():
                        try:
                            self._scores_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self._scores_queue.put(scores)

                    time.sleep(AUDIO_CONFIG['update_interval'])

        except Exception as e:
            print(f"[Audio] Capture error: {e}")

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def _classify(self, audio: np.ndarray, sr: int) -> dict:
        """Route to trained or heuristic classifier."""
        mfcc = self._extract_mfcc(audio, sr)

        if self._mode == 'trained' and self._model is not None:
            return self._classify_trained(mfcc)
        else:
            return self._classify_heuristic(audio, mfcc, sr)

    def _extract_mfcc(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract 13-coefficient MFCC feature vector.
        Matches the Edge Impulse DSP block configuration:
            n_mfcc=13, n_fft=512, hop_length=160 (10ms), win_length=400 (25ms)
        Returns a 1D array of mean MFCC coefficients (used as feature vector).
        """
        n_mfcc     = AUDIO_CONFIG['n_mfcc']
        n_fft      = AUDIO_CONFIG['n_fft']
        hop_length = AUDIO_CONFIG['hop_length']
        win_length = AUDIO_CONFIG['win_length']

        # Ensure float64 for FFT precision
        x = audio.astype(np.float64)

        # Pre-emphasis
        x = np.append(x[0], x[1:] - 0.97 * x[:-1])

        # Short-time Fourier transform (manual, no librosa dependency)
        frames = self._frame_signal(x, win_length, hop_length)
        window = np.hanning(win_length)
        frames *= window

        # Magnitude spectrum
        mag_spec = np.abs(np.fft.rfft(frames, n=n_fft))
        power_spec = (mag_spec ** 2) / n_fft

        # Mel filterbank
        mel_fb = self._mel_filterbank(sr, n_fft, n_mels=26, fmin=0, fmax=sr // 2)
        mel_energy = np.dot(power_spec, mel_fb.T)
        mel_energy = np.where(mel_energy == 0, np.finfo(float).eps, mel_energy)
        log_mel = np.log(mel_energy)

        # DCT to get MFCCs
        mfcc_matrix = self._dct(log_mel)[:, :n_mfcc]

        # Feature vector: mean across time frames
        return np.mean(mfcc_matrix, axis=0)

    def _classify_trained(self, mfcc: np.ndarray) -> dict:
        """Run inference using the trained sklearn pipeline."""
        proba = self._model.predict_proba([mfcc])[0]
        classes = AUDIO_MODEL_CONFIG['classes']
        scores = {c: float(p) for c, p in zip(classes, proba)}
        return scores

    def _classify_heuristic(
        self, audio: np.ndarray, mfcc: np.ndarray, sr: int
    ) -> dict:
        """
        Estimate Speech / Noise / Silence from low-level audio features.

        Rules (tuned to approximate MFCC-CNN behaviour):
            Silence  : RMS energy below threshold
            Speech   : mid-range spectral centroid + ZCR in voice band
            Noise    : everything else
        """
        cfg = AUDIO_CONFIG
        rms = float(np.sqrt(np.mean(audio ** 2)))

        # --- Silence ---
        if rms < cfg['silence_energy_threshold']:
            return {'speech': 0.02, 'noise': 0.05, 'silence': 0.93}

        # --- Spectral centroid ---
        mag = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
        centroid = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-9))

        # --- Zero-crossing rate ---
        zcr = float(np.mean(np.abs(np.diff(np.sign(audio)))) / 2)

        # --- Score speech likelihood ---
        centroid_in_range = cfg['speech_centroid_low'] < centroid < cfg['speech_centroid_high']
        zcr_in_range = cfg['speech_zcr_low'] < zcr < cfg['speech_zcr_high']

        # MFCC variance: speech has higher variance than stationary noise
        mfcc_var = float(np.var(mfcc))
        high_var = mfcc_var > 2.0

        speech_signals = sum([centroid_in_range, zcr_in_range, high_var])

        if speech_signals >= 2:
            # Strong speech indicators
            speech  = 0.55 + min(0.35, rms * 20)
            noise   = max(0.02, 1.0 - speech - 0.03)
            silence = 0.03
        elif speech_signals == 1:
            # Ambiguous
            speech  = 0.30 + min(0.20, rms * 10)
            noise   = 0.50
            silence = max(0.01, 1.0 - speech - noise)
        else:
            # Clear noise
            speech  = 0.05
            noise   = min(0.90, 0.60 + rms * 15)
            silence = max(0.01, 1.0 - speech - noise)

        # Normalise to sum to 1.0
        total = speech + noise + silence
        return {
            'speech':  round(speech  / total, 4),
            'noise':   round(noise   / total, 4),
            'silence': round(silence / total, 4),
        }

    # ------------------------------------------------------------------
    # DSP helpers (no librosa dependency)
    # ------------------------------------------------------------------

    @staticmethod
    def _frame_signal(
        signal: np.ndarray, frame_length: int, hop_length: int
    ) -> np.ndarray:
        n_frames = 1 + (len(signal) - frame_length) // hop_length
        indices = (
            np.tile(np.arange(frame_length), (n_frames, 1)) +
            np.tile(np.arange(n_frames) * hop_length, (frame_length, 1)).T
        )
        return signal[indices]

    @staticmethod
    def _mel_filterbank(
        sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
    ) -> np.ndarray:
        """Build a triangular mel filterbank."""
        def hz_to_mel(hz):
            return 2595 * np.log10(1 + hz / 700)
        def mel_to_hz(mel):
            return 700 * (10 ** (mel / 2595) - 1)

        mel_min = hz_to_mel(fmin)
        mel_max = hz_to_mel(fmax)
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

        fb = np.zeros((n_mels, n_fft // 2 + 1))
        for m in range(1, n_mels + 1):
            lo, center, hi = bin_points[m - 1], bin_points[m], bin_points[m + 1]
            for k in range(lo, center):
                fb[m - 1, k] = (k - lo) / (center - lo + 1e-9)
            for k in range(center, hi):
                fb[m - 1, k] = (hi - k) / (hi - center + 1e-9)
        return fb

    @staticmethod
    def _dct(x: np.ndarray) -> np.ndarray:
        """Type-II DCT across the last axis."""
        N = x.shape[-1]
        n = np.arange(N)
        k = np.arange(N)[:, None]
        dct_matrix = np.cos(np.pi * k * (2 * n + 1) / (2 * N))
        return x @ dct_matrix.T
