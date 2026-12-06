"""Pure-CPU unit tests for Stage 3 multi-style constraint-based piano arranger."""

from __future__ import annotations

import mido
import pytest

from src.stage2.pipeline import run_stage2_from_bundle
from src.stage3.midi_writer import write_arrangement_midi
from src.stage3.pipeline import arrange_manifest
from src.stage3.styles import load_style_profile
from tests.test_stage2_understanding import _build_synthetic_bundle


@pytest.mark.parametrize("style_name", ["ballad", "pop_virtuoso", "jazz_lounge", "classical_nocturne"])
def test_stage3_all_styles_pass_hard_playability_kpis(tmp_path, style_name):
    bundle = _build_synthetic_bundle(duration_sec=32.0, bpm=120.0)
    manifest, _ = run_stage2_from_bundle(bundle)
    style = load_style_profile(style_name)

    plan, summary = arrange_manifest(manifest, style)

    # Hard KPI invariants
    assert summary["total_notes"] > 40
    assert summary["spans_over_16st"] == 0
    assert summary["rh_max_span_st"] <= 12
    assert summary["lh_max_span_st"] <= 12
    assert summary["hand_crossings"] == 0
    assert summary["short_non_ornament_ratio"] < 0.01
    assert summary["velocity_separation_gap"] >= 15.0

    # MIDI write & readback integrity
    out_mid = write_arrangement_midi(plan, tmp_path / f"{style_name}.mid")
    assert out_mid.exists()
    mid = mido.MidiFile(str(out_mid))
    assert mid.type == 1
    assert len(mid.tracks) == 3  # Tempo + RH + LH
