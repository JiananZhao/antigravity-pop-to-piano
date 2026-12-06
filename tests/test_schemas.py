"""Unit tests for Step 0 dual contracts: features_schema and manifest (v1.2)."""

import numpy as np
import pytest
from pydantic import ValidationError

from src.features_schema import (
    FeaturesCacheBundle,
    FeaturesMeta,
    RawNoteEvent,
    load_features_cache,
    save_features_cache,
)
from src.manifest import (
    AudioMeta,
    BackendProvenance,
    BarInfo,
    BassNote,
    ChordEvent,
    KeySegment,
    MelodyNote,
    PopToPianoManifest,
    Provenance,
    TempoMap,
    TimeSignatureSegment,
    VocalRest,
    export_json_schema,
    load_manifest,
    save_manifest,
)


def _sample_provenance() -> Provenance:
    return Provenance(
        code_license="MIT",
        effective_output_license_tier="research_and_personal_only",
        backends={
            "separator": BackendProvenance(name="htdemucs", weight_license="research_only"),
            "vocal_melody": BackendProvenance(name="SOME", weight_license="cc_by_nc_sa_4_0"),
            "instrument_lead": BackendProvenance(name="basic-pitch-onnx", weight_license="permissive"),
        },
    )


def test_manifest_roundtrip_and_schema_export(tmp_path):
    manifest = PopToPianoManifest(
        provenance=_sample_provenance(),
        audio=AudioMeta(source_id="track_01", duration_sec=240.0, sample_rate=44100),
        tempo_map=TempoMap(
            primary_bpm=172.0,
            beats_sec=[0.0, 0.349, 0.698],
            downbeats_sec=[0.0],
            time_signatures=[TimeSignatureSegment(start=0.0, end=240.0, numerator=4, denominator=4)],
        ),
        key_segments=[
            KeySegment(start=0.0, end=180.0, key_root="G", key_root_pc=7, key_mode="major", confidence=0.92),
            KeySegment(start=180.0, end=240.0, key_root="Ab", key_root_pc=8, key_mode="major", confidence=0.89),
        ],
        bars=[
            BarInfo(
                bar_idx=0, start=0.0, end=1.395, energy_tier=1,
                vocal_active_ratio=0.75, other_active_ratio=0.80, drum_groove="driving",
            )
        ],
        chords=[
            ChordEvent(
                bar_idx=0, half_idx=0, start=0.0, end=0.698,
                symbol="G/B", root_pc=7, bass_pc=11, quality="maj",
                pitch_classes=[7, 11, 2], confidence=0.88,
            )
        ],
        bass_notes=[BassNote(start=0.0, end=0.698, pitch=47, confidence=0.9)],
        melody_lead=[
            MelodyNote(
                start=0.0, end=0.349, pitch=71, velocity_hint=0.8,
                confidence=0.91, source="vocal", phrase_id=0, ornament=False,
            )
        ],
        vocal_rests=[VocalRest(start=8.0, end=10.0, duration_beats=2.0, next_target_pitch=74)],
    )

    out_json = save_manifest(manifest, tmp_path / "manifest.json")
    loaded = load_manifest(out_json)
    assert loaded == manifest

    schema_path = export_json_schema(tmp_path / "manifest.schema.json")
    assert schema_path.exists()
    assert "key_segments" in schema_path.read_text(encoding="utf-8")


def test_key_root_pc_mismatch_rejected():
    with pytest.raises(ValidationError):
        KeySegment(start=0.0, end=10.0, key_root="G", key_root_pc=0, key_mode="major", confidence=0.9)


def test_provenance_cannot_claim_permissive_with_research_weights():
    with pytest.raises(ValidationError):
        Provenance(
            code_license="MIT",
            effective_output_license_tier="permissive",
            backends={"separator": BackendProvenance(name="htdemucs", weight_license="research_only")},
        )


def test_features_cache_roundtrip_and_shape_validation(tmp_path):
    T, T_c, C, T_b = 100, 20, 25, 50
    meta = FeaturesMeta(
        source_id="track_01",
        audio_duration_sec=10.0,
        btc_chord_vocab=[f"C{i}" for i in range(C)],
        some_raw_notes=[RawNoteEvent(start=1.0, end=1.5, pitch=72, confidence=0.9)],
        basic_pitch_other_notes=[RawNoteEvent(start=0.2, end=0.8, pitch=67, confidence=0.85)],
        independent_ref_f0_tracker="pyin",
        provenance=_sample_provenance(),
    )
    bundle = FeaturesCacheBundle(
        meta=meta,
        frame_times=np.linspace(0, 10, T, dtype=np.float32),
        cqt_bass=np.zeros((36, T), dtype=np.float32),
        chroma_other=np.zeros((12, T), dtype=np.float32),
        drums_onset_kick=np.zeros(T, dtype=np.float32),
        drums_onset_snare=np.zeros(T, dtype=np.float32),
        stem_rms=np.zeros((4, T), dtype=np.float32),
        btc_chord_probs=np.full((T_c, C), 1.0 / C, dtype=np.float32),
        beat_activations=np.zeros((T_b, 2), dtype=np.float32),
        independent_ref_f0=np.zeros(T, dtype=np.float32),
    )

    npz_p, meta_p = save_features_cache(bundle, tmp_path / "fixture_01")
    assert npz_p.exists() and meta_p.exists()

    loaded = load_features_cache(tmp_path / "fixture_01")
    assert loaded.meta == meta
    assert loaded.btc_chord_probs.shape == (T_c, C)

    bad = FeaturesCacheBundle(**{**bundle.__dict__, "cqt_bass": np.zeros((12, T), dtype=np.float32)})
    with pytest.raises(ValueError):
        bad.validate_arrays()
