"""Pure-CPU unit tests for Stage 2 musical understanding (tempo, key, melody, chords)."""

from __future__ import annotations

import numpy as np

from src.features_schema import FeaturesCacheBundle, FeaturesMeta, RawNoteEvent
from src.manifest import BackendProvenance, Provenance
from src.stage2.pipeline import run_stage2_from_bundle


def _build_synthetic_bundle(duration_sec: float = 32.0, bpm: float = 120.0) -> FeaturesCacheBundle:
    sr = 22050
    hop = 256
    fps = sr / hop
    T = int(duration_sec * fps)
    frame_times = (np.arange(T, dtype=np.float32) / float(fps)).astype(np.float32)

    # Beat activations at 50 fps (120 BPM = 0.5s/beat, 4/4 = 2.0s/bar)
    beat_fps = 50.0
    T_b = int(duration_sec * beat_fps)
    beat_act = np.zeros((T_b, 2), dtype=np.float32)
    step_sec = 60.0 / bpm
    t = 0.0
    b_idx = 0
    while t < duration_sec:
        f = int(round(t * beat_fps))
        if f < T_b:
            beat_act[f, 0] = 0.95
            if b_idx % 4 == 0:
                beat_act[f, 1] = 0.95
        t += step_sec
        b_idx += 1

    # G major harmony across all 32s: G (pc=7), B (pc=11), D (pc=2)
    chroma_other = np.full((12, T), 0.05, dtype=np.float32)
    chroma_other[[7, 11, 2], :] = 0.90

    # Bass on G2 (MIDI 43 -> bin 43 - 24 = 19)
    cqt_bass = np.full((36, T), 0.02, dtype=np.float32)
    cqt_bass[19, :] = 1.50

    stem_rms = np.full((4, T), 0.15, dtype=np.float32)
    drums_kick = np.zeros(T, dtype=np.float32)
    drums_snare = np.zeros(T, dtype=np.float32)

    # BTC probs: 100% G:maj
    vocab = ["C:maj", "G:maj", "D:maj", "E:min", "N"]
    btc_probs = np.zeros((200, len(vocab)), dtype=np.float32)
    btc_probs[:, 1] = 0.92
    btc_probs[:, 0] = 0.08

    # Vocal sings 0-16s; instrument lead takes over 16-32s
    vocal_notes = [
        RawNoteEvent(start=float(i), end=float(i) + 0.8, pitch=67 + (i % 3) * 2, confidence=0.9, velocity=0.8)
        for i in range(0, 16, 2)
    ]
    other_notes = [
        RawNoteEvent(start=float(i), end=float(i) + 0.8, pitch=74 + (i % 2) * 2, confidence=0.85, velocity=0.75)
        for i in range(0, 32, 2)
    ]

    prov = Provenance(
        code_license="MIT",
        effective_output_license_tier="permissive",
        backends={"synth": BackendProvenance(name="synthetic", weight_license="permissive")},
    )
    meta = FeaturesMeta(
        source_id="synth_g_major",
        audio_duration_sec=duration_sec,
        btc_chord_vocab=vocab,
        some_raw_notes=vocal_notes,
        basic_pitch_other_notes=other_notes,
        provenance=prov,
    )
    return FeaturesCacheBundle(
        meta=meta,
        frame_times=frame_times,
        cqt_bass=cqt_bass,
        chroma_other=chroma_other,
        drums_onset_kick=drums_kick,
        drums_onset_snare=drums_snare,
        stem_rms=stem_rms,
        btc_chord_probs=btc_probs,
        beat_activations=beat_act,
    )


def test_stage2_end_to_end_understanding():
    bundle = _build_synthetic_bundle()
    manifest, summary = run_stage2_from_bundle(bundle)

    assert abs(manifest.tempo_map.primary_bpm - 120.0) < 2.0
    assert len(manifest.bars) >= 15
    assert manifest.key_segments[0].key_root == "G"
    assert manifest.key_segments[0].key_mode == "major"

    # Vocal should own 0-16s, instrument_lead should take over 16-32s
    sources = {m.source for m in manifest.melody_lead}
    assert "vocal" in sources
    assert "instrument_lead" in sources
    late_notes = [m for m in manifest.melody_lead if m.start >= 17.0]
    assert len(late_notes) >= 6
    assert all(m.source == "instrument_lead" for m in late_notes)

    # Chords should predominantly resolve to G major
    g_chords = [c for c in manifest.chords if c.symbol == "G"]
    assert len(g_chords) >= int(0.8 * len(manifest.chords))
    assert len(manifest.bass_notes) >= 1
    assert summary["primary_bpm"] == manifest.tempo_map.primary_bpm
