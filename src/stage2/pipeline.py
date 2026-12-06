"""Stage 2 pure-CPU musical understanding pipeline: features_cache -> manifest.json (v1.2)."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

from src.features_schema import FeaturesCacheBundle, load_features_cache
from src.manifest import AudioMeta, PopToPianoManifest, save_manifest
from src.stage2.chord_voting import extract_bass_and_chords
from src.stage2.key_detection import detect_key_segments
from src.stage2.melody_fusion import fuse_dual_melody
from src.stage2.tempo_grid import build_tempo_and_bars


def run_stage2_from_bundle(bundle: FeaturesCacheBundle) -> Tuple[PopToPianoManifest, Dict[str, object]]:
    """Convert a loaded Stage 1 FeaturesCacheBundle into a validated PopToPianoManifest."""
    t0 = time.time()
    meta = bundle.meta
    dur = meta.audio_duration_sec

    # 1. Tempo grid & section-smoothed bar energy/groove
    tempo_map, bars = build_tempo_and_bars(
        beat_activations=bundle.beat_activations,
        frame_times=bundle.frame_times,
        stem_rms=bundle.stem_rms,
        drums_onset_kick=bundle.drums_onset_kick,
        drums_onset_snare=bundle.drums_onset_snare,
        duration_sec=dur,
    )

    # 2. Segmented key detection
    key_segments = detect_key_segments(
        chroma_other=bundle.chroma_other,
        cqt_bass=bundle.cqt_bass,
        frame_times=bundle.frame_times,
        bars=bars,
        duration_sec=dur,
    )

    # 3a. Initial vocal-guided three-way chord voting (avoids noisy polyphonic `other` notes biasing chords)
    vocal_only_mel, _ = fuse_dual_melody(
        vocal_raw_notes=meta.some_raw_notes,
        other_raw_notes=[],
        primary_bpm=tempo_map.primary_bpm,
        beats_sec=tempo_map.beats_sec,
        frame_times=bundle.frame_times,
        voc_rms=bundle.stem_rms[0],
        other_rms=bundle.stem_rms[3],
    )

    chords, bass_notes = extract_bass_and_chords(
        btc_chord_probs=bundle.btc_chord_probs,
        btc_chord_vocab=meta.btc_chord_vocab,
        cqt_bass=bundle.cqt_bass,
        chroma_other=bundle.chroma_other,
        stem_rms=bundle.stem_rms,
        frame_times=bundle.frame_times,
        bars=bars,
        key_segments=key_segments,
        melody_lead=vocal_only_mel,
        duration_sec=dur,
    )

    # 3b. Full chord-aware dual-track melody fusion (smooth instrumental lead + chorus reuse)
    melody_lead, vocal_rests = fuse_dual_melody(
        vocal_raw_notes=meta.some_raw_notes,
        other_raw_notes=meta.basic_pitch_other_notes,
        primary_bpm=tempo_map.primary_bpm,
        beats_sec=tempo_map.beats_sec,
        frame_times=bundle.frame_times,
        voc_rms=bundle.stem_rms[0],
        other_rms=bundle.stem_rms[3],
        chords=chords,
        bars=bars,
    )

    manifest = PopToPianoManifest(
        provenance=meta.provenance,
        audio=AudioMeta(
            source_id=meta.source_id,
            duration_sec=dur,
            sample_rate=44100,
        ),
        tempo_map=tempo_map,
        key_segments=key_segments,
        bars=bars,
        chords=chords,
        bass_notes=bass_notes,
        melody_lead=melody_lead,
        vocal_rests=vocal_rests,
    )

    elapsed = round(time.time() - t0, 3)
    src_counts = Counter(m.source for m in melody_lead)
    groove_counts = Counter(b.drum_groove for b in bars)
    tier_counts = Counter(b.energy_tier for b in bars)
    top_chords = Counter(c.symbol for c in chords).most_common(8)
    max_gap = 0.0
    if len(melody_lead) >= 2:
        max_gap = round(max(melody_lead[i + 1].start - melody_lead[i].end for i in range(len(melody_lead) - 1)), 2)

    summary: Dict[str, object] = {
        "source_id": meta.source_id,
        "elapsed_sec": elapsed,
        "primary_bpm": tempo_map.primary_bpm,
        "time_signature": f"{tempo_map.time_signatures[0].numerator}/{tempo_map.time_signatures[0].denominator}",
        "bars_count": len(bars),
        "energy_tier_counts": dict(sorted(tier_counts.items())),
        "drum_groove_counts": dict(groove_counts),
        "key_segments": [
            {"start": k.start, "end": k.end, "key": f"{k.key_root} {k.key_mode}", "conf": k.confidence}
            for k in key_segments
        ],
        "melody_total": len(melody_lead),
        "melody_by_source": dict(src_counts),
        "max_melody_gap_sec": max_gap,
        "vocal_rests_count": len(vocal_rests),
        "chords_count": len(chords),
        "top_chords": top_chords,
        "bass_notes_count": len(bass_notes),
    }
    return manifest, summary


def run_stage2(cache_dir: str | Path, out_manifest_path: str | Path) -> Tuple[Path, Dict[str, object]]:
    bundle = load_features_cache(cache_dir)
    manifest, summary = run_stage2_from_bundle(bundle)
    saved = save_manifest(manifest, out_manifest_path)
    summary["manifest_path"] = str(saved)
    return saved, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Pure-CPU Understanding -> manifest.json")
    parser.add_argument("--cache-dir", required=True, help="Directory containing features_cache.npz & features_meta.json")
    parser.add_argument("--out", required=True, help="Output manifest.json path")
    args = parser.parse_args()

    _, summary = run_stage2(args.cache_dir, args.out)
    print("\n=== Stage 2 Understanding Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
