#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

SAMPLE_RATE = 44100
CLIP_DURATION = 2.0
N_MELS = 128
HOP_LENGTH_SPEC = 512
N_FFT = 2048
TIME_FRAMES = 172
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION)


def extract_log_mel_spectrogram(audio_clip: np.ndarray) -> np.ndarray:
    import librosa

    mel_spec = librosa.feature.melspectrogram(
        y=audio_clip,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH_SPEC,
        n_fft=N_FFT,
        fmax=SAMPLE_RATE // 2,
    )
    log_mel_spec = np.log1p(mel_spec)
    spec = log_mel_spec.T.astype(np.float32)
    if spec.shape[0] < TIME_FRAMES:
        pad_length = TIME_FRAMES - spec.shape[0]
        spec = np.pad(spec, ((0, pad_length), (0, 0)), mode="constant")
    elif spec.shape[0] > TIME_FRAMES:
        spec = spec[:TIME_FRAMES]
    return spec


def audio_to_model_input(audio_mono: np.ndarray) -> np.ndarray:
    audio_mono = np.asarray(audio_mono, dtype=np.float32).reshape(-1)
    if audio_mono.size < CLIP_SAMPLES:
        audio_mono = np.pad(audio_mono, (0, CLIP_SAMPLES - audio_mono.size), mode="constant")
    elif audio_mono.size > CLIP_SAMPLES:
        audio_mono = audio_mono[:CLIP_SAMPLES]
    spec = extract_log_mel_spectrogram(audio_mono)
    return spec[..., np.newaxis]


def load_thresholds(path: str, names: list, fallback: float) -> np.ndarray:
    with open(path, "r") as f:
        data = json.load(f)

    if "thresholds" in data and isinstance(data["thresholds"], dict):
        data = data["thresholds"]

    return np.array([float(data.get(name, fallback)) for name in names], dtype=np.float32)


def threshold_label(thresholds) -> str:
    if np.ndim(thresholds) == 0:
        return f"{float(thresholds):.3f}"
    return "per-class"


def format_predictions(probs: np.ndarray, names: list, thresholds, top_k: int | None) -> str:
    row = probs[0]
    k = 3 if top_k is None else top_k
    idx = np.argsort(-row)[:k]
    top_scores = " | ".join(f"{names[i]}={row[i]:.3f}" for i in idx)

    detected = []
    for i, name in enumerate(names):
        threshold = float(thresholds[i]) if np.ndim(thresholds) > 0 else float(thresholds)
        if row[i] >= threshold:
            detected.append(f"{name}={row[i]:.3f}")

    detected_text = " | ".join(detected) if detected else "(none above threshold)"
    return f"detected: {detected_text} || top {k}: {top_scores}"


def load_wav_mono_44100(path: str) -> np.ndarray:
    import librosa

    audio, sr = librosa.load(path, sr=None, mono=True)
    audio = audio.astype(np.float32)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio


def record_block(num_samples: int, device, channels: int = 1) -> np.ndarray:
    import sounddevice as sd

    frames = int(num_samples)
    rec = sd.rec(
        frames,
        samplerate=SAMPLE_RATE,
        channels=channels,
        dtype="float32",
        device=device,
        blocking=True,
    )
    if channels == 1:
        return rec.reshape(-1).copy()
    return rec.mean(axis=1).astype(np.float32)


def run_mic_loop(model, args) -> None:
    step_samples = int(SAMPLE_RATE * args.step)
    if step_samples < 1 or step_samples > CLIP_SAMPLES:
        print("--step must be in (0, 2] seconds for this buffer layout", file=sys.stderr)
        sys.exit(1)

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    print(
        f"Listening: rate={SAMPLE_RATE} step={args.step}s "
        f"threshold={threshold_label(args.thresholds_values)} device={device!r}",
        flush=True,
    )

    if args.step >= CLIP_DURATION - 1e-6:
        while True:
            audio = record_block(CLIP_SAMPLES, device=device)
            spec = audio_to_model_input(audio)
            probs = model.predict(spec[np.newaxis, ...], verbose=0)
            ts = datetime.now().isoformat(timespec="seconds")
            line = format_predictions(probs, args.class_names, args.thresholds_values, args.top_k)
            print(f"{ts}  {line}", flush=True)
    else:
        buf = record_block(CLIP_SAMPLES, device=device)
        while True:
            spec = audio_to_model_input(buf)
            probs = model.predict(spec[np.newaxis, ...], verbose=0)
            ts = datetime.now().isoformat(timespec="seconds")
            line = format_predictions(probs, args.class_names, args.thresholds_values, args.top_k)
            print(f"{ts}  {line}", flush=True)
            new = record_block(step_samples, device=device)
            buf = np.concatenate([buf[step_samples:], new])


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    default_weights = os.path.join(script_dir, "best_model.weights.h5")
    default_thresholds = os.path.join(script_dir, "optimal_thresholds.json")

    parser = argparse.ArgumentParser(description="Realtime Branchformer inference (WM8960 / any mic)")
    parser.add_argument("--weights", default=default_weights, help="Path to best_model.weights.h5")
    parser.add_argument("--step", type=float, default=2.0, help="Seconds between predictions (<=2; 1.0 = 50%% hop)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Fallback threshold when no class threshold file is used")
    parser.add_argument(
        "--thresholds",
        default=default_thresholds,
        help="Per-class thresholds JSON from the notebook; default uses optimal_thresholds.json if present",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Number of top scores to print every run (default: 3)")
    parser.add_argument("--device", default=None, help="sounddevice input device (index or name); default system default")
    parser.add_argument("--wav", default=None, help="Process one 2s window from WAV (resampled to 44100 mono) and exit")
    args = parser.parse_args()

    from load_model import TARGET_CLASSES, get_model

    args.class_names = TARGET_CLASSES
    args.thresholds_values = args.threshold

    if args.thresholds:
        if os.path.isfile(args.thresholds):
            args.thresholds_values = load_thresholds(args.thresholds, TARGET_CLASSES, args.threshold)
            print(f"Loaded thresholds from {args.thresholds}")
        elif args.thresholds != default_thresholds:
            print(f"Thresholds file not found: {args.thresholds}", file=sys.stderr)
            sys.exit(1)

    if not os.path.isfile(args.weights):
        print(f"Weights not found: {args.weights}", file=sys.stderr)
        print("Copy best_model.weights.h5 into this folder .", file=sys.stderr)
        sys.exit(1)

    model = get_model(weights_path=args.weights)

    if args.wav:
        audio = load_wav_mono_44100(args.wav)
        spec = audio_to_model_input(audio)
        probs = model.predict(spec[np.newaxis, ...], verbose=0)
        print(format_predictions(probs, args.class_names, args.thresholds_values, args.top_k))
        return

    run_mic_loop(model, args)


if __name__ == "__main__":
    main()
