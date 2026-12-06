"""Pure-CPU unit tests for Stage 4 independent anti-inflation MIDI audit gate."""

from __future__ import annotations

import json

import numpy as np

from src.manifest import BackendProvenance
from src.stage2.pipeline import run_stage2_from_bundle
from src.stage3.midi_writer import write_arrangement_midi
from src.stage3.pipeline import arrange_manifest
from src.stage3.styles import load_style_profile
from src.stage4.audit import audit_midi
from tests.test_stage2_understanding import _build_synthetic_bundle


def test_stage4_independent_audit_passes_and_propagates_provenance(tmp_path):
    bundle = _build_synthetic_bundle(duration_sec=32.0, bpm=120.0)
    f0 = np.zeros_like(bundle.frame_times)
    f0[bundle.frame_times < 16.0] = 392.0
    bundle.independent_ref_f0 = f0
    bundle.meta.independent_ref_f0_tracker = "librosa.yin"

    manifest, _ = run_stage2_from_bundle(bundle)
    style = load_style_profile("ballad")
    plan, _ = arrange_manifest(manifest, style)

    mid_path = write_arrangement_midi(plan, tmp_path / "ballad.mid")
    audit_path = tmp_path / "audit_report.json"

    report = audit_midi(
        midi_path=mid_path,
        manifest=manifest,
        features_bundle=bundle,
        out_json_path=audit_path,
        strict=True,
    )

    assert audit_path.exists()
    loaded = json.loads(audit_path.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
    assert loaded["failed_gates"] == []
    assert loaded["metrics"]["spans_over_16st"] == 0
    assert loaded["metrics"]["hand_crossings"] == 0
    assert loaded["metrics"]["velocity_separation_gap"] >= 15.0
    assert loaded["metrics"]["pedal_blur_ratio"] < 0.03
    assert "provenance" in loaded
    assert loaded["provenance"]["code_license"] == "MIT"
    assert loaded["melody_anti_inflation_audit"]["ref_f0_tracker"] == "librosa.yin"


def test_stage4_strict_mode_rejects_fallback_backends_and_fluidr3(tmp_path):
    bundle = _build_synthetic_bundle(duration_sec=32.0, bpm=120.0)
    bundle.meta.provenance.backends["chord_recognition"] = BackendProvenance(
        name="chroma-template-fallback", weight_license="permissive"
    )
    manifest, _ = run_stage2_from_bundle(bundle)
    plan, _ = arrange_manifest(manifest, load_style_profile("lead_sheet"))
    mid_path = write_arrangement_midi(plan, tmp_path / "lead_sheet.mid")

    report = audit_midi(
        midi_path=mid_path,
        manifest=manifest,
        render_info={"renderer": "fluidsynth (FluidR3_GM.sf2)"},
        strict=True,
    )
    assert report["passed"] is False
    gates_str = " | ".join(report["failed_gates"])
    assert "degraded_backend" in gates_str
    assert "degraded_renderer" in gates_str
