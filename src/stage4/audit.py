"""Stage 4 anti-inflation independent MIDI audit gate (`audit_report.json`).

Reads back the exported `.mid` file independently via `mido` and verifies:
1. Physical playability: 0 spans > 16st, hand crossings == 0, <80ms non-ornament ratio < 5%.
2. Dynamic separation: RH top-voice melody mean velocity - inner accompaniment mean velocity >= +15.
3. Pedal clarity: fraction of CC64 sustain spans with dissonant low-bass clashes (< MIDI 52) < 3%.
4. Anti-inflation Top-Voice-Only melody coverage & independent reference F0 pitch accuracy
   (compares ONLY the highest simultaneous RH pitch against `independent_ref_f0` from librosa.yin).
5. Strict backend integrity (v2.1): flags any silent fallback backend or FluidR3_GM degradation.
6. Provenance & license-tier propagation from `manifest.json`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np

from src.features_schema import FeaturesCacheBundle
from src.manifest import PopToPianoManifest


@dataclass
class _MidNote:
    start: float
    end: float
    pitch: int
    velocity: int
    track_idx: int


def _parse_midi_tracks(midi_path: Path) -> Tuple[List[_MidNote], List[_MidNote], List[Tuple[float, float]]]:
    """Independently read RH notes, LH notes, and CC64 sustain spans from Type-1 MIDI."""
    mid = mido.MidiFile(str(midi_path))
    tpb = mid.ticks_per_beat

    tempo = 500000
    for msg in mid.tracks[0]:
        if msg.type == "set_tempo":
            tempo = msg.tempo
            break

    def _extract_track(track: mido.MidiTrack, t_idx: int) -> Tuple[List[_MidNote], List[Tuple[float, int]]]:
        cur_sec = 0.0
        active: Dict[int, Tuple[float, int]] = {}
        notes: List[_MidNote] = []
        cc64: List[Tuple[float, int]] = []
        for msg in track:
            if msg.time > 0:
                cur_sec += float(mido.tick2second(msg.time, tpb, tempo))
            if msg.type == "control_change" and msg.control == 64:
                cc64.append((cur_sec, int(msg.value)))
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.note in active:
                    st, vel = active.pop(msg.note)
                    if cur_sec > st:
                        notes.append(_MidNote(st, cur_sec, int(msg.note), vel, t_idx))
                active[msg.note] = (cur_sec, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    st, vel = active.pop(msg.note)
                    if cur_sec > st:
                        notes.append(_MidNote(st, cur_sec, int(msg.note), vel, t_idx))
        notes.sort(key=lambda n: (n.start, n.pitch))
        return notes, cc64

    rh_notes: List[_MidNote] = []
    lh_notes: List[_MidNote] = []
    all_cc64: List[Tuple[float, int]] = []

    if len(mid.tracks) >= 3:
        rh_notes, cc1 = _extract_track(mid.tracks[1], 1)
        lh_notes, cc2 = _extract_track(mid.tracks[2], 2)
        all_cc64 = sorted(cc1 + cc2, key=lambda x: x[0])
    else:
        for idx, tr in enumerate(mid.tracks):
            ns, cc = _extract_track(tr, idx)
            for n in ns:
                (rh_notes if n.pitch >= 60 else lh_notes).append(n)
            all_cc64.extend(cc)
        all_cc64.sort(key=lambda x: x[0])

    pedal_spans: List[Tuple[float, float]] = []
    down_t: Optional[float] = None
    for t, val in all_cc64:
        if val >= 64 and down_t is None:
            down_t = t
        elif val < 64 and down_t is not None:
            if t > down_t + 0.02:
                pedal_spans.append((down_t, t))
            down_t = None

    return rh_notes, lh_notes, pedal_spans


def _hand_spans(notes: List[_MidNote]) -> List[int]:
    if not notes:
        return [0]
    spans: List[int] = []
    i = 0
    while i < len(notes):
        cluster = [notes[i].pitch]
        j = i + 1
        while j < len(notes) and (notes[j].start - notes[i].start) <= 0.035:
            cluster.append(notes[j].pitch)
            j += 1
        spans.append(max(cluster) - min(cluster))
        i = j
    return spans


def audit_midi(
    midi_path: str | Path,
    manifest: Optional[PopToPianoManifest] = None,
    features_bundle: Optional[FeaturesCacheBundle] = None,
    render_info: Optional[Dict[str, object]] = None,
    out_json_path: Optional[str | Path] = None,
    strict: bool = True,
) -> Dict[str, object]:
    """Run full independent anti-inflation audit on exported MIDI and optionally save JSON."""
    mid_p = Path(midi_path)
    rh, lh, pedal_spans = _parse_midi_tracks(mid_p)
    all_notes = rh + lh

    rh_spans = _hand_spans(rh)
    lh_spans = _hand_spans(lh)
    spans_over_16 = sum(1 for s in (rh_spans + lh_spans) if s > 16)

    short_lt_80 = sum(1 for n in all_notes if (n.end - n.start) < 0.080)
    short_ratio = short_lt_80 / max(1, len(all_notes))

    top_vels: List[int] = []
    inner_vels: List[int] = []
    i = 0
    while i < len(rh):
        cluster = [rh[i]]
        j = i + 1
        while j < len(rh) and (rh[j].start - rh[i].start) <= 0.035:
            cluster.append(rh[j])
            j += 1
        top_note = max(cluster, key=lambda n: n.pitch)
        top_vels.append(top_note.velocity)
        for n in cluster:
            if n is not top_note:
                inner_vels.append(n.velocity)
        i = j

    for n in lh:
        if n.pitch >= 45:
            inner_vels.append(n.velocity)

    top_vel_mean = float(np.mean(top_vels)) if top_vels else 0.0
    inner_vel_mean = float(np.mean(inner_vels)) if inner_vels else 0.0
    vel_gap = top_vel_mean - inner_vel_mean

    crossings = 0
    for ln in lh:
        if any(rn.start < ln.end and rn.end > ln.start and ln.pitch > rn.pitch - 2 for rn in rh):
            crossings += 1

    # Pedal harmonic blur: fraction of pedal spans containing dissonant low-bass clashes (< MIDI 52)
    low_bass = [n for n in lh if n.pitch < 52]
    dissonant_intervals = {1, 2, 6, 10, 11}
    blur_spans = 0
    for p_st, p_en in pedal_spans:
        pcs = sorted({n.pitch % 12 for n in low_bass if n.start >= p_st - 0.08 and n.start < p_en - 0.05})
        has_clash = any(((b - a) % 12) in dissonant_intervals for idx, a in enumerate(pcs) for b in pcs[idx + 1 :])
        if has_clash:
            blur_spans += 1
    pedal_blur_ratio = blur_spans / max(1, len(pedal_spans))

    # Anti-inflation Top-Voice-Only melody coverage & independent ref F0 pitch accuracy
    melody_audit: Dict[str, object] = {}
    if features_bundle is not None and features_bundle.independent_ref_f0 is not None:
        ft = features_bundle.frame_times
        ref_f0 = features_bundle.independent_ref_f0
        voiced_idx = np.where(ref_f0 > 65.0)[0]
        if len(voiced_idx) > 0:
            top_pitch_grid = np.zeros(len(ft), dtype=np.int16)
            for n in rh:
                i0 = int(np.searchsorted(ft, n.start))
                i1 = int(np.searchsorted(ft, n.end))
                if i1 > i0:
                    cur = top_pitch_grid[i0:i1]
                    top_pitch_grid[i0:i1] = np.maximum(cur, n.pitch)

            voiced_top = top_pitch_grid[voiced_idx]
            covered_mask = voiced_top > 0
            coverage = float(np.mean(covered_mask))

            if np.any(covered_mask):
                ref_midi = np.round(69.0 + 12.0 * np.log2(ref_f0[voiced_idx[covered_mask]] / 440.0)).astype(np.int16)
                arr_midi = voiced_top[covered_mask]
                diff_pc = np.abs((arr_midi % 12) - (ref_midi % 12))
                diff_pc = np.minimum(diff_pc, 12 - diff_pc)
                pitch_acc_1st = float(np.mean(diff_pc <= 1))
            else:
                pitch_acc_1st = 0.0

            melody_audit = {
                "ref_f0_tracker": features_bundle.meta.independent_ref_f0_tracker or "independent_f0",
                "voiced_frames": int(len(voiced_idx)),
                "top_voice_vocal_coverage": round(coverage, 4),
                "top_voice_pitch_accuracy_1st": round(pitch_acc_1st, 4),
            }

    # Instrumental melody smoothness & chord-tone alignment audit (closes vocal-only blindspot)
    inst_audit: Dict[str, object] = {}
    if manifest is not None and manifest.melody_lead:
        inst_notes = [m for m in manifest.melody_lead if m.source == "instrument_lead"]
        if len(inst_notes) >= 2:
            consec_pairs = 0
            leaps_gt_9 = 0
            for idx in range(1, len(inst_notes)):
                gap = inst_notes[idx].start - inst_notes[idx - 1].end
                if gap < 1.2:
                    consec_pairs += 1
                    if abs(inst_notes[idx].pitch - inst_notes[idx - 1].pitch) > 9:
                        leaps_gt_9 += 1
            leap_ratio = leaps_gt_9 / max(1, consec_pairs)
        else:
            consec_pairs = 0
            leaps_gt_9 = 0
            leap_ratio = 0.0

        long_inst = [m for m in inst_notes if (m.end - m.start) >= 0.25]
        long_on_chord = 0
        for m in long_inst:
            ch = next((c for c in manifest.chords if c.start <= m.start < c.end), None)
            if ch is not None and ch.pitch_classes and (m.pitch % 12) in ch.pitch_classes:
                long_on_chord += 1
        long_chord_ratio = long_on_chord / max(1, len(long_inst))

        inst_audit = {
            "inst_note_count": len(inst_notes),
            "inst_consec_pairs": consec_pairs,
            "inst_leaps_gt_9st": leaps_gt_9,
            "inst_large_leap_ratio_gt_9st": round(leap_ratio, 4),
            "inst_long_notes_ge_250ms": len(long_inst),
            "inst_long_note_chord_tone_ratio": round(long_chord_ratio, 4),
        }

    # LH triad 3rd coverage (detects hollow 1-5-8 power-chord regression in block_chord/chords)
    lh_chord_groups = 0
    lh_groups_with_third = 0
    if lh and manifest is not None and manifest.chords:
        k_i = 0
        while k_i < len(lh):
            grp = [lh[k_i]]
            k_j = k_i + 1
            while k_j < len(lh) and (lh[k_j].start - lh[k_i].start) <= 0.080:
                grp.append(lh[k_j])
                k_j += 1
            if len(grp) >= 3:
                lh_chord_groups += 1
                ch = next((c for c in manifest.chords if c.start - 0.05 <= grp[0].start < c.end), None)
                ref_pc = ch.root_pc if (ch is not None and ch.quality != "N") else (min(n.pitch for n in grp) % 12)
                ivs = {(n.pitch - ref_pc) % 12 for n in grp}
                if 3 in ivs or 4 in ivs or 5 in ivs:  # major 3rd, minor 3rd, or sus4
                    lh_groups_with_third += 1
            k_i = k_j
    lh_triad_third_ratio = lh_groups_with_third / max(1, lh_chord_groups)

    # Evaluate hard CI gates (v2.1.1 tightened)
    failed_gates: List[str] = []
    if spans_over_16 > 0:
        failed_gates.append(f"spans_over_16st={spans_over_16} (must be 0)")
    if crossings > 0:
        failed_gates.append(f"hand_crossings={crossings} (must be 0)")
    if short_ratio >= 0.05:
        failed_gates.append(f"short_note_ratio_lt_80ms={short_ratio:.4f} (threshold < 0.05)")
    if vel_gap < 15.0:
        failed_gates.append(f"velocity_separation_gap={vel_gap:.2f} (threshold >= 15.0)")
    if pedal_blur_ratio >= 0.03:
        failed_gates.append(f"pedal_blur_ratio={pedal_blur_ratio:.4f} (threshold < 0.03)")

    if strict:
        # Block silent backend fallbacks in provenance
        if manifest is not None:
            for b_key, b_prov in manifest.provenance.backends.items():
                if "fallback" in b_prov.name.lower():
                    failed_gates.append(f"degraded_backend[{b_key}]={b_prov.name} (strict mode forbids fallback)")
        # Block FluidR3_GM degradation in render
        if render_info is not None:
            renderer_str = str(render_info.get("renderer", ""))
            if "fluidr3_gm" in renderer_str.lower():
                failed_gates.append(f"degraded_renderer={renderer_str} (strict mode requires Salamander Grand Piano)")
        # Catch broken melody transcription via independent ref F0 (on real tracks with >= 2000 voiced frames)
        if melody_audit and int(melody_audit.get("voiced_frames", 0)) >= 2000:
            acc = float(melody_audit.get("top_voice_pitch_accuracy_1st", 0.0))
            if acc < 0.60:
                failed_gates.append(f"top_voice_pitch_accuracy_1st={acc:.4f} (threshold >= 0.60)")
        # Catch choppy/erratic instrumental lead (closes vocal-only blindspot)
        if inst_audit and int(inst_audit.get("inst_consec_pairs", 0)) >= 20:
            lr = float(inst_audit.get("inst_large_leap_ratio_gt_9st", 0.0))
            if lr >= 0.15:
                failed_gates.append(f"inst_large_leap_ratio_gt_9st={lr:.4f} (threshold < 0.15)")
        if inst_audit and int(inst_audit.get("inst_long_notes_ge_250ms", 0)) >= 10:
            cr = float(inst_audit.get("inst_long_note_chord_tone_ratio", 0.0))
            if cr < 0.65:
                failed_gates.append(f"inst_long_note_chord_tone_ratio={cr:.4f} (threshold >= 0.65)")
        # Catch hollow 1-5-8 power-chord regression in block-chord LH voicings
        if lh_chord_groups >= 10 and lh_triad_third_ratio < 0.80:
            failed_gates.append(f"lh_triad_third_coverage={lh_triad_third_ratio:.4f} (threshold >= 0.80)")

    report: Dict[str, object] = {
        "midi_file": mid_p.name,
        "strict": strict,
        "passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "metrics": {
            "total_notes": len(all_notes),
            "rh_notes": len(rh),
            "lh_notes": len(lh),
            "rh_max_span_st": max(rh_spans),
            "lh_max_span_st": max(lh_spans),
            "spans_over_16st": spans_over_16,
            "hand_crossings": crossings,
            "short_note_ratio_lt_80ms": round(short_ratio, 4),
            "top_voice_mean_vel": round(top_vel_mean, 2),
            "inner_mean_vel": round(inner_vel_mean, 2),
            "velocity_separation_gap": round(vel_gap, 2),
            "pedal_spans": len(pedal_spans),
            "pedal_blur_spans": blur_spans,
            "pedal_blur_ratio": round(pedal_blur_ratio, 4),
            "lh_chord_groups": lh_chord_groups,
            "lh_triad_third_coverage": round(lh_triad_third_ratio, 4),
        },
        "melody_anti_inflation_audit": melody_audit,
        "instrumental_melody_audit": inst_audit,
    }

    if render_info is not None:
        report["render"] = render_info

    if manifest is not None:
        report["provenance"] = json.loads(manifest.provenance.model_dump_json())

    if out_json_path is not None:
        out_p = Path(out_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
