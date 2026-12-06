"""Acoustic feature extraction from separated stems for Stage 2 pure-CPU understanding.

Computes all frame-aligned arrays required by `FeaturesCacheBundle`:
- frame_times: float32[T]
- cqt_bass: float32[36, T] (C1..B3, 12 bins/octave)
- chroma_other: float32[12, T]
- drums_onset_kick: float32[T] (low band <= 150 Hz)
- drums_onset_snare: float32[T] (mid-high band 150..4000 Hz)
- stem_rms: float32[4, T] aligned to ["vocals", "bass", "drums", "other"]
- independent_ref_f0: float32[T] Hz (librosa.yin on vocals, independent of SOME)
"""

from __future__ import annotations

from typing import Dict, Tuple

import librosa
import numpy as np

STEM_ORDER = ("vocals", "bass", "drums", "other")


def _to_mono_resampled(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Convert [C, N] or [N] waveform to mono float32 at target_sr."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        mono = arr.mean(axis=0) if arr.shape[0] <= 8 else arr.mean(axis=1)
    else:
        mono = arr
    if orig_sr != target_sr:
        mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _pad_or_trim_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) == target_len:
        return arr
    if len(arr) > target_len:
        return arr[:target_len]
    return np.pad(arr, (0, target_len - len(arr)), mode="constant")


def _pad_or_trim_2d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[1] == target_len:
        return arr
    if arr.shape[1] > target_len:
        return arr[:, :target_len]
    return np.pad(arr, ((0, 0), (0, target_len - arr.shape[1])), mode="constant")


def extract_stem_features(
    stems: Dict[str, np.ndarray],
    orig_sr: int,
    feature_sr: int = 22050,
    hop_length: int = 256,
    compute_ref_f0: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract all frame-aligned acoustic features from separated stems.

    Args:
        stems: Mapping containing "vocals", "bass", "drums", "other" waveforms.
        orig_sr: Sample rate of input stems (typically 44100 Hz from Demucs).
        feature_sr: Feature extraction sample rate (default 22050 Hz).
        hop_length: Frame hop length in samples (default 256 -> ~11.6 ms/frame).
        compute_ref_f0: Whether to compute independent vocal F0 via librosa.yin.

    Returns:
        Dict with float32 arrays matching `FeaturesCacheBundle`.
    """
    missing = [s for s in STEM_ORDER if s not in stems]
    if missing:
        raise ValueError(f"Missing required stems: {missing}")

    mono = {name: _to_mono_resampled(stems[name], orig_sr, feature_sr) for name in STEM_ORDER}
    min_samples = min(len(y) for y in mono.values())
    if min_samples == 0:
        raise ValueError("Input stems are empty")
    mono = {name: y[:min_samples] for name, y in mono.items()}

    # Canonical frame grid from RMS of vocals
    rms_list = [
        librosa.feature.rms(y=mono[name], frame_length=2048, hop_length=hop_length)[0]
        for name in STEM_ORDER
    ]
    n_frames = len(rms_list[0])
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=feature_sr, hop_length=hop_length).astype(np.float32)
    stem_rms = np.vstack([_pad_or_trim_1d(r, n_frames) for r in rms_list]).astype(np.float32)

    # Bass CQT: C1 (32.703 Hz, MIDI 24) .. B3 (MIDI 59), 36 bins (12 bins/octave)
    cqt_bass_raw = np.abs(
        librosa.cqt(
            y=mono["bass"],
            sr=feature_sr,
            hop_length=hop_length,
            fmin=float(librosa.note_to_hz("C1")),
            n_bins=36,
            bins_per_octave=12,
        )
    )
    cqt_bass = _pad_or_trim_2d(cqt_bass_raw, n_frames).astype(np.float32)

    # Other-stem chroma (12 pitch classes C..B)
    chroma_raw = librosa.feature.chroma_cqt(
        y=mono["other"],
        sr=feature_sr,
        hop_length=hop_length,
        n_chroma=12,
    )
    chroma_other = _pad_or_trim_2d(chroma_raw, n_frames).astype(np.float32)

    # Drum kick (low band <= 150 Hz) & snare (mid-high 150..4000 Hz) onset envelopes
    drums_mel = librosa.feature.melspectrogram(
        y=mono["drums"],
        sr=feature_sr,
        n_fft=2048,
        hop_length=hop_length,
        n_mels=64,
        fmin=20.0,
        fmax=8000.0,
    )
    mel_freqs = librosa.mel_frequencies(n_mels=64, fmin=20.0, fmax=8000.0)
    kick_mask = mel_freqs <= 150.0
    snare_mask = (mel_freqs > 150.0) & (mel_freqs <= 4000.0)

    kick_db = librosa.power_to_db(np.maximum(drums_mel[kick_mask], 1e-10), ref=np.max)
    snare_db = librosa.power_to_db(np.maximum(drums_mel[snare_mask], 1e-10), ref=np.max)
    drums_onset_kick = _pad_or_trim_1d(
        librosa.onset.onset_strength(S=kick_db, sr=feature_sr, hop_length=hop_length),
        n_frames,
    ).astype(np.float32)
    drums_onset_snare = _pad_or_trim_1d(
        librosa.onset.onset_strength(S=snare_db, sr=feature_sr, hop_length=hop_length),
        n_frames,
    ).astype(np.float32)

    out: Dict[str, np.ndarray] = {
        "frame_times": frame_times,
        "cqt_bass": cqt_bass,
        "chroma_other": chroma_other,
        "drums_onset_kick": drums_onset_kick,
        "drums_onset_snare": drums_onset_snare,
        "stem_rms": stem_rms,
    }

    if compute_ref_f0:
        # Independent vocal F0 reference using librosa.yin (distinct from SOME)
        f0 = librosa.yin(
            y=mono["vocals"],
            fmin=float(librosa.note_to_hz("C2")),
            fmax=float(librosa.note_to_hz("C6")),
            sr=feature_sr,
            frame_length=2048,
            hop_length=hop_length,
        )
        f0 = _pad_or_trim_1d(np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0), n_frames).astype(np.float32)
        # Gate unvoiced/silent vocal frames using relative vocal RMS threshold
        vocal_rms = stem_rms[0]
        rms_thresh = max(1e-4, float(np.percentile(vocal_rms, 95)) * 0.08)
        f0[vocal_rms < rms_thresh] = 0.0
        # Filter boundary hits of yin search range
        f0[(f0 <= 66.0) | (f0 >= 1040.0)] = 0.0
        out["independent_ref_f0"] = f0

    return out
