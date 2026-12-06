"""Zero-TensorFlow Spotify Basic Pitch ONNX inference via onnxruntime (Python 3.13 safe).

Verified ONNX tensor mapping from spotify/basic-pitch/basic_pitch/inference.py:
- Input:  "serving_default_input_2:0" -> float32[batch, 43844, 1] (22050 Hz mono)
- Output: "StatefulPartitionedCall:1" -> note    float32[batch, 172, 88] (MIDI 21..108)
- Output: "StatefulPartitionedCall:2" -> onset   float32[batch, 172, 88]
- Output: "StatefulPartitionedCall:0" -> contour float32[batch, 172, 264]
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np

from src.features_schema import RawNoteEvent
from src.manifest import BackendProvenance

BASIC_PITCH_ONNX_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/main/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)
AUDIO_SAMPLE_RATE = 22050
FFT_HOP = 256
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE / FFT_HOP  # 86.1328125 Hz
AUDIO_N_SAMPLES = 43844
ANNOT_N_FRAMES = 172
OVERLAPPING_FRAMES = 30
OVERLAP_LEN = OVERLAPPING_FRAMES * FFT_HOP  # 7680
HOP_SIZE = AUDIO_N_SAMPLES - OVERLAP_LEN    # 36164
MIDI_OFFSET = 21  # A0


def ensure_basic_pitch_onnx(cache_dir: str | Path) -> Path:
    """Download nmp.onnx (Apache-2.0, ~230 KB) into cache_dir if not present."""
    d = Path(cache_dir) / "models"
    d.mkdir(parents=True, exist_ok=True)
    onnx_path = d / "basic_pitch_nmp.onnx"
    if not onnx_path.exists() or onnx_path.stat().st_size < 100_000:
        urllib.request.urlretrieve(BASIC_PITCH_ONNX_URL, str(onnx_path))
    return onnx_path


def window_audio_mono(audio_mono: np.ndarray) -> Tuple[np.ndarray, int]:
    """Slice 22050 Hz mono waveform into overlapping [N_win, 43844, 1] windows."""
    y = np.asarray(audio_mono, dtype=np.float32)
    orig_len = len(y)
    pad_front = OVERLAP_LEN // 2
    y_padded = np.concatenate([np.zeros(pad_front, dtype=np.float32), y])

    windows: List[np.ndarray] = []
    for start in range(0, len(y_padded), HOP_SIZE):
        chunk = y_padded[start : start + AUDIO_N_SAMPLES]
        if len(chunk) < AUDIO_N_SAMPLES:
            chunk = np.pad(chunk, (0, AUDIO_N_SAMPLES - len(chunk)), mode="constant")
        windows.append(chunk)
        if start + AUDIO_N_SAMPLES >= len(y_padded):
            break

    batch = np.stack(windows, axis=0)[:, :, np.newaxis].astype(np.float32)
    return batch, orig_len


def unwrap_windows(window_outputs: np.ndarray, orig_audio_samples: int) -> np.ndarray:
    """Stitch [N_win, 172, D] overlapping window predictions into [T, D]."""
    half_ov = OVERLAPPING_FRAMES // 2
    trimmed = window_outputs[:, half_ov : ANNOT_N_FRAMES - half_ov, :]
    stitched = trimmed.reshape(-1, window_outputs.shape[-1])
    expected_frames = max(1, int(np.floor(orig_audio_samples / FFT_HOP)))
    if len(stitched) > expected_frames:
        stitched = stitched[:expected_frames]
    return stitched.astype(np.float32)


def decode_note_events(
    note_probs: np.ndarray,
    onset_probs: np.ndarray,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_sec: float = 0.10,
    min_midi: int = 21,
    max_midi: int = 108,
) -> List[RawNoteEvent]:
    """Decode [T, 88] note & onset posteriors into RawNoteEvent list."""
    n_frames, n_pitches = note_probs.shape
    if n_frames == 0 or n_pitches != 88:
        return []

    events: List[RawNoteEvent] = []
    min_frames = max(1, int(round(min_note_sec * ANNOTATIONS_FPS)))

    for p_idx in range(88):
        midi_pitch = MIDI_OFFSET + p_idx
        if midi_pitch < min_midi or midi_pitch > max_midi:
            continue

        n_col = note_probs[:, p_idx]
        o_col = onset_probs[:, p_idx]

        # Local peaks in onset curve above onset_threshold
        onset_frames: List[int] = []
        for t in range(n_frames):
            val = float(o_col[t])
            if val < onset_threshold:
                continue
            prev_v = float(o_col[t - 1]) if t > 0 else 0.0
            next_v = float(o_col[t + 1]) if t + 1 < n_frames else 0.0
            if val >= prev_v and val >= next_v:
                if not onset_frames or (t - onset_frames[-1]) >= 2:
                    onset_frames.append(t)

        # Track each onset forward while note_probs remains above frame_threshold
        for i, start_f in enumerate(onset_frames):
            next_onset = onset_frames[i + 1] if i + 1 < len(onset_frames) else n_frames
            end_f = start_f + 1
            grace = 0
            while end_f < next_onset:
                if float(n_col[end_f]) >= frame_threshold:
                    grace = 0
                else:
                    grace += 1
                    if grace > 2:
                        end_f -= grace - 1
                        break
                end_f += 1

            if (end_f - start_f) < min_frames:
                continue

            seg_probs = n_col[start_f:end_f]
            conf = float(np.clip(np.mean(seg_probs), 0.0, 1.0))
            vel = float(np.clip(0.5 * float(o_col[start_f]) + 0.5 * float(np.max(seg_probs)), 0.0, 1.0))
            start_sec = float(start_f) / ANNOTATIONS_FPS
            end_sec = float(end_f) / ANNOTATIONS_FPS
            if end_sec > start_sec:
                events.append(
                    RawNoteEvent(
                        start=round(start_sec, 4),
                        end=round(end_sec, 4),
                        pitch=midi_pitch,
                        confidence=round(conf, 4),
                        velocity=round(vel, 4),
                    )
                )

    events.sort(key=lambda e: (e.start, -e.pitch))
    return events


def transcribe_basic_pitch_onnx(
    wav: np.ndarray,
    orig_sr: int,
    cache_dir: str | Path,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_sec: float = 0.10,
    batch_size: int = 16,
) -> Tuple[List[RawNoteEvent], BackendProvenance]:
    """Run Basic Pitch ONNX on mono/stereo waveform and return RawNoteEvent list."""
    import onnxruntime as ort

    onnx_path = ensure_basic_pitch_onnx(cache_dir)
    arr = np.asarray(wav, dtype=np.float32)
    mono = arr.mean(axis=0) if arr.ndim == 2 else arr
    if orig_sr != AUDIO_SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=AUDIO_SAMPLE_RATE)

    windows, orig_len = window_audio_mono(mono)
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    sess = ort.InferenceSession(str(onnx_path), providers=providers)

    note_chunks: List[np.ndarray] = []
    onset_chunks: List[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        sub = windows[i : i + batch_size]
        note_out, onset_out, _contour_out = sess.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": sub},
        )
        note_chunks.append(note_out)
        onset_chunks.append(onset_out)

    note_mat = unwrap_windows(np.concatenate(note_chunks, axis=0), orig_len)
    onset_mat = unwrap_windows(np.concatenate(onset_chunks, axis=0), orig_len)

    events = decode_note_events(
        note_mat,
        onset_mat,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        min_note_sec=min_note_sec,
    )
    prov = BackendProvenance(
        name="basic-pitch-onnx",
        version="icassp_2022",
        weight_license="permissive",
        notes="spotify/basic-pitch nmp.onnx (Apache-2.0) executed via onnxruntime without TensorFlow.",
    )
    return events, prov
