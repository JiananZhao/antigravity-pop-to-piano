"""Stage 3 pure-CPU multi-style arrangement pipeline: manifest.json -> playable .mid."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

from src.manifest import PopToPianoManifest, load_manifest
from src.stage3.expression import apply_expression_and_pedal
from src.stage3.midi_writer import write_arrangement_midi
from src.stage3.models import ArrangementPlan
from src.stage3.playability import compute_playability_telemetry, enforce_playability
from src.stage3.styles import StyleProfile, load_style_profile
from src.stage3.textures import generate_arrangement_notes
from src.stage3.voicing_dp import solve_voicings_dp


def arrange_manifest(
    manifest: PopToPianoManifest,
    style: StyleProfile,
) -> Tuple[ArrangementPlan, Dict[str, object]]:
    """Arrange a PopToPianoManifest into a playable ArrangementPlan using `style`."""
    t0 = time.time()
    jazz_mode = "jazz" in style.name.lower()

    voicings = solve_voicings_dp(
        chords=manifest.chords,
        melody_lead=manifest.melody_lead,
        jazz_mode=jazz_mode,
    )
    raw_rh, raw_lh = generate_arrangement_notes(manifest, voicings, style)
    pedal_events = apply_expression_and_pedal(manifest, raw_rh, raw_lh, style)
    rh_notes, lh_notes = enforce_playability(raw_rh, raw_lh, max_rh_span=12, max_lh_span=12)

    ts = manifest.tempo_map.time_signatures[0] if manifest.tempo_map.time_signatures else None
    plan = ArrangementPlan(
        style_name=style.name,
        primary_bpm=manifest.tempo_map.primary_bpm,
        time_sig_num=ts.numerator if ts else 4,
        time_sig_den=ts.denominator if ts else 4,
        rh_notes=rh_notes,
        lh_notes=lh_notes,
        pedal_events=pedal_events,
    )

    telemetry = compute_playability_telemetry(rh_notes, lh_notes)
    summary: Dict[str, object] = {
        "source_id": manifest.audio.source_id,
        "style": style.name,
        "elapsed_sec": round(time.time() - t0, 3),
        "pedal_events": len(pedal_events),
        **telemetry,
    }
    return plan, summary


def run_stage3(
    manifest_path: str | Path,
    style_name_or_path: str | Path,
    out_midi_path: str | Path,
) -> Tuple[Path, Dict[str, object]]:
    manifest = load_manifest(manifest_path)
    style = load_style_profile(style_name_or_path)
    plan, summary = arrange_manifest(manifest, style)
    saved = write_arrangement_midi(plan, out_midi_path)
    summary["output_midi"] = str(saved)
    return saved, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 Multi-Style Constraint-Based Piano Arranger")
    parser.add_argument("--manifest", required=True, help="Path to Stage 2 manifest.json")
    parser.add_argument("--style", default="ballad", help="Style name (ballad, pop_virtuoso, jazz_lounge, classical_nocturne) or YAML path")
    parser.add_argument("--out", required=True, help="Output path for dual-track .mid")
    args = parser.parse_args()

    _, summary = run_stage3(args.manifest, args.style, args.out)
    print("\n=== Stage 3 Arrangement Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
