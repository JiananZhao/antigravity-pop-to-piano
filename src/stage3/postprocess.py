"""Hybrid Neural-Frontend Post-Processor (`src.stage3.postprocess`).

Takes any raw polyphonic piano cover MIDI (e.g., neural arrangement / transcription output)
plus a Stage 2 `manifest.json` (BTC chords, SOME vocal melody, bar energy tiers) and applies
non-destructive, musical engineering upgrades:
1. Micro-fragment cleanup: merges same-pitch stutters, drops quiet <80ms glitches, extends valid short notes.
2. Gap-aware RH/LH hand separation + physical playability enforcement (0 spans > 12st, 0 hand crossings).
3. Conservative SOME vocal top-voice pitch anchoring (fixes isolated non-chord glitches without erasing flow).
4. Musical 3-tier velocity layering preserving the original performance's phrasing contour
   (target melody-vs-inner gap: 18..26; low bass < MIDI 52 capped at <= 68).
5. Clean syncopated CC64 sustain pedal rebuilt strictly from BTC chord changes (< 2% harmonic blur).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np

from src.manifest import ChordEvent, MelodyNote, PopToPianoManifest, load_manifest
from src.stage3.midi_writer import write_arrangement_midi
from src.stage3.models import ArrangementPlan, PedalEvent, PianoNote
from src.stage3.playability import compute_playability_telemetry, enforce_playability


def _clamp_vel(v: float, lo: int = 28, hi: int = 112) -> int:
    return max(lo, min(hi, int(round(v))))


def _read_raw_midi_notes(midi_path: Path) -> List[Tuple[float, float, int, int]]:
    """Read all notes as (start_sec, end_sec, pitch, velocity) handling multi-tempo MIDI cleanly."""
    mid = mido.MidiFile(str(midi_path))
    merged = mido.merge_tracks(mid.tracks)
    tpb = mid.ticks_per_beat
    tempo = 500000
    cur_sec = 0.0
    active: Dict[int, List[Tuple[float, int]]] = {}
    notes: List[Tuple[float, float, int, int]] = []

    for msg in merged:
        if msg.time > 0:
            cur_sec += float(mido.tick2second(msg.time, tpb, tempo))
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active.setdefault(int(msg.note), []).append((cur_sec, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            stk = active.get(int(msg.note))
            if stk:
                st, vel = stk.pop(0)
                if cur_sec > st + 0.01:
                    notes.append((st, cur_sec, int(msg.note), vel))

    # Close any hanging notes cleanly
    for pitch, stk in active.items():
        for st, vel in stk:
            if cur_sec > st + 0.02:
                notes.append((st, cur_sec, pitch, vel))

    notes.sort(key=lambda x: (x[0], x[2]))
    return notes


def _clean_fragments(
    raw_notes: List[Tuple[float, float, int, int]],
) -> List[Tuple[float, float, int, int]]:
    """Merge same-pitch stutters, drop quiet <75ms non-top glitches, and extend valid short notes."""
    if not raw_notes:
        return []

    # 1. Merge same-pitch stutters (gap <= 75ms when at least one segment is short <= 140ms)
    by_pitch: Dict[int, List[Tuple[float, float, int, int]]] = {}
    for st, en, p, v in raw_notes:
        lst = by_pitch.setdefault(p, [])
        if lst:
            pst, pen, pp, pv = lst[-1]
            if (st - pen) <= 0.075 and ((en - st) <= 0.14 or (pen - pst) <= 0.14):
                lst[-1] = (pst, max(pen, en), pp, max(pv, v))
                continue
        lst.append((st, en, p, v))

    flat = [item for lst in by_pitch.values() for item in lst]
    flat.sort(key=lambda x: (x[0], -x[2]))

    # 2. Identify local top pitch per 45ms onset cluster so we never drop melodic ornaments
    kept: List[Tuple[float, float, int, int]] = []
    i = 0
    while i < len(flat):
        cluster = [flat[i]]
        j = i + 1
        while j < len(flat) and (flat[j][0] - flat[i][0]) <= 0.045:
            cluster.append(flat[j])
            j += 1
        top_p = max(x[2] for x in cluster)
        for st, en, p, v in cluster:
            dur = en - st
            # Drop ultra-short quiet inner artifacts
            if dur < 0.075 and p < top_p and v < 52:
                continue
            # Gently extend surviving short notes to >= 0.095s for natural piano resonance
            if dur < 0.095:
                en = st + 0.095
            kept.append((st, en, p, v))
        i = j

    # 3. Trim any same-pitch overlap created by extension
    by_pitch2: Dict[int, List[Tuple[float, float, int, int]]] = {}
    for st, en, p, v in sorted(kept, key=lambda x: (x[0], x[2])):
        lst = by_pitch2.setdefault(p, [])
        if lst and st < lst[-1][1]:
            pst, pen, pp, pv = lst[-1]
            new_end = max(pst + 0.05, st - 0.008)
            lst[-1] = (pst, new_end, pp, pv)
        lst.append((st, en, p, v))

    out = [item for lst in by_pitch2.values() for item in lst]
    out.sort(key=lambda x: (x[0], x[2]))
    return out


def _split_hands_smart(
    notes: List[Tuple[float, float, int, int]],
) -> Tuple[List[PianoNote], List[PianoNote]]:
    """Split single-track piano notes into playable RH & LH hands using gap-aware clustering."""
    rh: List[PianoNote] = []
    lh: List[PianoNote] = []
    if not notes:
        return rh, lh

    i = 0
    while i < len(notes):
        cluster = [notes[i]]
        j = i + 1
        while j < len(notes) and (notes[j][0] - notes[i][0]) <= 0.035:
            cluster.append(notes[j])
            j += 1
        cluster.sort(key=lambda x: x[2])  # ascending pitch

        if len(cluster) == 1:
            st, en, p, v = cluster[0]
            hand = "RH" if p >= 58 else "LH"
            role = "melody" if hand == "RH" else ("lh_bass" if p < 50 else "lh_inner")
            target = rh if hand == "RH" else lh
            target.append(PianoNote(start=round(st, 4), end=round(en, 4), pitch=p, velocity=v, hand=hand, role=role))
        else:
            pitches = [x[2] for x in cluster]
            span = pitches[-1] - pitches[0]
            if span <= 12:
                # Whole cluster fits in one hand
                mid_p = 0.5 * (pitches[0] + pitches[-1])
                hand = "RH" if mid_p >= 59 else "LH"
                for idx, (st, en, p, v) in enumerate(cluster):
                    if hand == "RH":
                        role = "melody" if idx == len(cluster) - 1 else "rh_harmony"
                        rh.append(PianoNote(start=round(st, 4), end=round(en, 4), pitch=p, velocity=v, hand="RH", role=role))
                    else:
                        role = "lh_bass" if idx == 0 else "lh_inner"
                        lh.append(PianoNote(start=round(st, 4), end=round(en, 4), pitch=p, velocity=v, hand="LH", role=role))
            else:
                # Split cluster at the best gap near middle C (MIDI 56..64) so both hands stay <= 12st
                best_split = 1
                best_score = -1e9
                for s in range(1, len(cluster)):
                    lh_part = pitches[:s]
                    rh_part = pitches[s:]
                    lh_span = lh_part[-1] - lh_part[0]
                    rh_span = rh_part[-1] - rh_part[0]
                    gap = rh_part[0] - lh_part[-1]
                    mid_dist = abs(0.5 * (lh_part[-1] + rh_part[0]) - 59.0)
                    span_pen = max(0, lh_span - 12) * 4.0 + max(0, rh_span - 12) * 4.0
                    sc = gap - 0.35 * mid_dist - span_pen
                    if sc > best_score:
                        best_score = sc
                        best_split = s

                for idx, (st, en, p, v) in enumerate(cluster[:best_split]):
                    role = "lh_bass" if idx == 0 else "lh_inner"
                    lh.append(PianoNote(start=round(st, 4), end=round(en, 4), pitch=p, velocity=v, hand="LH", role=role))
                rh_part_notes = cluster[best_split:]
                for idx, (st, en, p, v) in enumerate(rh_part_notes):
                    role = "melody" if idx == len(rh_part_notes) - 1 else "rh_harmony"
                    rh.append(PianoNote(start=round(st, 4), end=round(en, 4), pitch=p, velocity=v, hand="RH", role=role))
        i = j

    return rh, lh


def _anchor_top_voice_and_layer_velocities(
    rh: List[PianoNote],
    lh: List[PianoNote],
    manifest: PopToPianoManifest,
) -> Dict[str, int]:
    """Conservatively correct non-chord top-voice glitches using SOME vocal melody,
    then apply musical 3-tier velocity layering preserving original phrasing contour."""
    bars = manifest.bars
    chords = manifest.chords
    vocal_mel = [m for m in manifest.melody_lead if m.source == "vocal"]

    def _tier_at(t: float) -> int:
        for b in bars:
            if b.start <= t < b.end:
                return b.energy_tier
        return 1

    def _chord_pcs_at(t: float) -> Optional[set[int]]:
        for ch in chords:
            if ch.start <= t < ch.end:
                return set(ch.pitch_classes) if ch.pitch_classes else None
        return None

    def _vocal_at(t: float) -> Optional[MelodyNote]:
        for vm in vocal_mel:
            if vm.start - 0.12 <= t <= vm.end + 0.08:
                return vm
        return None

    # Compute original velocity stats to preserve relative phrasing
    all_v = [n.velocity for n in (rh + lh)]
    v_p10 = float(np.percentile(all_v, 10)) if all_v else 45.0
    v_p90 = float(np.percentile(all_v, 90)) if all_v else 95.0
    v_span = max(10.0, v_p90 - v_p10)

    def _norm_orig(v: int) -> float:
        return float(np.clip((v - v_p10) / v_span, 0.0, 1.0))

    pitch_corrections = 0
    # Tag RH top voice per 35ms onset cluster & conservatively correct obvious vocal pitch glitches
    rh.sort(key=lambda n: (n.start, n.pitch))
    i = 0
    while i < len(rh):
        cluster = [rh[i]]
        j = i + 1
        while j < len(rh) and (rh[j].start - rh[i].start) <= 0.035:
            cluster.append(rh[j])
            j += 1
        top = max(cluster, key=lambda n: n.pitch)
        cpcs = _chord_pcs_at(top.start)
        vm = _vocal_at(top.start)

        # Conservative pitch anchoring: only nudge if top voice is off by 1-2st from SOME vocal,
        # is NOT a chord tone, and SOME vocal pitch IS a chord tone.
        if vm is not None and cpcs is not None:
            diff_pc = (vm.pitch - top.pitch) % 12
            if diff_pc > 6:
                diff_pc -= 12
            if 1 <= abs(diff_pc) <= 2 and (top.pitch % 12) not in cpcs and (vm.pitch % 12) in cpcs:
                cand_p = top.pitch + diff_pc
                if 55 <= cand_p <= 96 and all(cand_p != other.pitch for other in cluster if other is not top):
                    top.pitch = cand_p
                    pitch_corrections += 1

        tier_norm = _tier_at(top.start) / 3.0
        for n in cluster:
            orig_n = _norm_orig(n.velocity)
            if n is top:
                n.role = "melody"
                # Luminous singing top voice (72..92), preserving phrasing contour + bar energy
                target = 72.0 + 11.0 * orig_n + 9.0 * tier_norm
                n.velocity = _clamp_vel(target, lo=70, hi=94)
            else:
                n.role = "rh_harmony"
                # Warm supportive RH inner voice (52..68) -> ~22 vel below top melody (target 18..26)
                target = 52.0 + 9.0 * orig_n + 7.0 * tier_norm
                n.velocity = _clamp_vel(target, lo=48, hi=68)
        i = j

    # Shape LH bass & inner accompaniment
    lh.sort(key=lambda n: (n.start, n.pitch))
    k = 0
    while k < len(lh):
        cluster = [lh[k]]
        m = k + 1
        while m < len(lh) and (lh[m].start - lh[k].start) <= 0.035:
            cluster.append(lh[m])
            m += 1
        lowest = min(cluster, key=lambda n: n.pitch)
        tier_norm = _tier_at(lowest.start) / 3.0
        for n in cluster:
            orig_n = _norm_orig(n.velocity)
            if n is lowest and n.pitch < 52:
                n.role = "lh_bass"
                target = 54.0 + 7.0 * orig_n + 7.0 * tier_norm
                n.velocity = _clamp_vel(target, lo=50, hi=68)
            else:
                n.role = "lh_inner"
                target = 52.0 + 9.0 * orig_n + 7.0 * tier_norm
                vel = _clamp_vel(target, lo=48, hi=68)
                if n.pitch < 52:
                    vel = min(vel, 66)
                n.velocity = vel
        k = m

    return {"vocal_pitch_corrections": pitch_corrections}


def _build_clean_btc_pedal(manifest: PopToPianoManifest) -> List[PedalEvent]:
    """Rebuild clean syncopated CC64 sustain pedal strictly from BTC chord changes."""
    pedal_events: List[PedalEvent] = []
    if not manifest.chords:
        return pedal_events

    rel_offset = -0.015
    press_delay = 0.055
    prev_sig = None
    last_up = 0.0

    for idx, ch in enumerate(manifest.chords):
        if (ch.end - ch.start) < 0.25:
            continue
        sig = (ch.root_pc, ch.bass_pc, ch.quality)
        need_change = (prev_sig is None) or (sig != prev_sig) or (ch.half_idx == 0)
        if not need_change:
            continue
        t_rel = max(last_up, ch.start + rel_offset)
        if prev_sig is not None:
            pedal_events.append(PedalEvent(time=round(t_rel, 4), value=0))
            last_up = t_rel
        if ch.quality != "N":
            t_press = min(ch.end - 0.06, t_rel + press_delay)
            if t_press > t_rel + 0.01:
                pedal_events.append(PedalEvent(time=round(t_press, 4), value=127))
        prev_sig = sig

    end_t = manifest.chords[-1].end
    pedal_events.append(PedalEvent(time=round(end_t, 4), value=0))
    return pedal_events


def postprocess_neural_midi(
    input_midi_path: str | Path,
    manifest: PopToPianoManifest,
    out_midi_path: str | Path,
) -> Tuple[Path, Dict[str, object]]:
    """Run full hybrid post-processing on a raw neural piano MIDI using Stage 2 manifest."""
    t0 = time.time()
    raw_notes = _read_raw_midi_notes(Path(input_midi_path))
    cleaned_notes = _clean_fragments(raw_notes)
    rh, lh = _split_hands_smart(cleaned_notes)
    layer_info = _anchor_top_voice_and_layer_velocities(rh, lh, manifest)
    rh, lh = enforce_playability(rh, lh, max_rh_span=12, max_lh_span=12)
    pedals = _build_clean_btc_pedal(manifest)

    ts_num = manifest.tempo_map.time_signatures[0].numerator if manifest.tempo_map.time_signatures else 4
    ts_den = manifest.tempo_map.time_signatures[0].denominator if manifest.tempo_map.time_signatures else 4
    plan = ArrangementPlan(
        style_name="hybrid_postprocessed",
        primary_bpm=manifest.tempo_map.primary_bpm,
        time_sig_num=ts_num,
        time_sig_den=ts_den,
        rh_notes=rh,
        lh_notes=lh,
        pedal_events=pedals,
    )
    saved = write_arrangement_midi(plan, out_midi_path)
    tel = compute_playability_telemetry(rh, lh)
    summary: Dict[str, object] = {
        "input_midi": str(input_midi_path),
        "output_midi": str(saved),
        "elapsed_sec": round(time.time() - t0, 3),
        "raw_note_count": len(raw_notes),
        "cleaned_note_count": len(cleaned_notes),
        "pedal_events": len(pedals),
        **layer_info,
        **tel,
    }
    return saved, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid Neural-Frontend Piano MIDI Post-Processor")
    parser.add_argument("--input-midi", required=True, help="Raw polyphonic piano MIDI (e.g., Route B / Pop2Piano)")
    parser.add_argument("--manifest", required=True, help="Stage 2 manifest.json (BTC chords + SOME vocal)")
    parser.add_argument("--out", required=True, help="Output cleaned dual-track .mid")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    _, summary = postprocess_neural_midi(args.input_midi, manifest, args.out)
    print("\n=== Hybrid Post-Processing Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
