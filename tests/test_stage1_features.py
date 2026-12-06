"""Pure-CPU unit tests for Stage 1 acoustic feature extraction and Basic Pitch decoding."""

from __future__ import annotations

import numpy as np

from src.features_schema import FeaturesCacheBundle, FeaturesMeta, save_features_cache, load_features_cache
from src.manifest import BackendProvenance, Provenance
from src.stage1.audio_features import extract_stem_features
from src.stage1.basic_pitch_onnx import (
    ANNOT_N_FRAMES,
    AUDIO_N_SAMPLES,
    decode_note_events,
    unwrap_windows,
    window_audio_mono,
)


def _sine(freq_hz: float, duration_sec: float, sr: int = 44100, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_extract_stem_features_shapes_and_ref_f0(tmp_path):
    sr = 44100
    dur = 2.0
    vocals = np.stack([_sine(440.0, dur, sr), _sine(440.0, dur, sr)], axis=0)  # A4
    bass = np.stack([_sine(110.0, dur, sr), _sine(110.0, dur, sr)], axis=0)    # A2
    drums = np.zeros((2, int(dur * sr)), dtype=np.float32)
    drums[:, ::22050] = 0.8  # impulses
    other = np.stack([_sine(261.63, dur, sr), _sine(329.63, dur, sr)], axis=0)

    feats = extract_stem_features(
        {"vocals": vocals, "bass": bass, "drums": drums, "other": other},
        orig_sr=sr,
        feature_sr=22050,
        hop_length=256,
        compute_ref_f0=True,
    )

    T = len(feats["frame_times"])
    assert T > 100
    assert feats["cqt_bass"].shape == (36, T)
    assert feats["chroma_other"].shape == (12, T)
    assert feats["drums_onset_kick"].shape == (T,)
    assert feats["drums_onset_snare"].shape == (T,)
    assert feats["stem_rms"].shape == (4, T)
    assert feats["independent_ref_f0"].shape == (T,)

    # Independent YIN tracker on 440 Hz vocal sine should track ~440 Hz in middle frames
    voiced = feats["independent_ref_f0"][20:-20]
    voiced = voiced[voiced > 0]
    assert len(voiced) > 10
    assert abs(float(np.median(voiced)) - 440.0) < 10.0

    # End-to-end compatibility with FeaturesCacheBundle
    prov = Provenance(
        code_license="MIT",
        effective_output_license_tier="permissive",
        backends={"test": BackendProvenance(name="synthetic", weight_license="permissive")},
    )
    meta = FeaturesMeta(
        source_id="synthetic_a4",
        audio_duration_sec=dur,
        btc_chord_vocab=["A:min", "N"],
        independent_ref_f0_tracker="librosa.yin",
        provenance=prov,
    )
    bundle = FeaturesCacheBundle(
        meta=meta,
        frame_times=feats["frame_times"],
        cqt_bass=feats["cqt_bass"],
        chroma_other=feats["chroma_other"],
        drums_onset_kick=feats["drums_onset_kick"],
        drums_onset_snare=feats["drums_onset_snare"],
        stem_rms=feats["stem_rms"],
        btc_chord_probs=np.full((20, 2), 0.5, dtype=np.float32),
        beat_activations=np.zeros((100, 2), dtype=np.float32),
        independent_ref_f0=feats["independent_ref_f0"],
    )
    save_features_cache(bundle, tmp_path)
    loaded = load_features_cache(tmp_path)
    assert loaded.cqt_bass.shape == (36, T)


def test_basic_pitch_windowing_and_note_decoder():
    # 3.0 seconds at 22050 Hz
    y = np.zeros(22050 * 3, dtype=np.float32)
    windows, orig_len = window_audio_mono(y)
    assert windows.ndim == 3
    assert windows.shape[1:] == (AUDIO_N_SAMPLES, 1)

    fake_out = np.zeros((windows.shape[0], ANNOT_N_FRAMES, 88), dtype=np.float32)
    unwrapped = unwrap_windows(fake_out, orig_len)
    assert unwrapped.shape[1] == 88
    assert unwrapped.shape[0] > 200

    # Inject a synthetic C4 (MIDI 60 -> index 39) note lasting ~0.35s (30 frames)
    note_probs = np.zeros((100, 88), dtype=np.float32)
    onset_probs = np.zeros((100, 88), dtype=np.float32)
    idx_c4 = 60 - 21
    onset_probs[10, idx_c4] = 0.9
    note_probs[10:40, idx_c4] = 0.85

    events = decode_note_events(note_probs, onset_probs, onset_threshold=0.5, frame_threshold=0.3, min_note_sec=0.10)
    assert len(events) == 1
    assert events[0].pitch == 60
    assert events[0].confidence > 0.8
    assert 0.30 <= (events[0].end - events[0].start) <= 0.40
