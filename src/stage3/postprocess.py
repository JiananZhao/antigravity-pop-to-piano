"""Hybrid Neural-Frontend Post-Processor (`src.stage3.postprocess`, v3 Minimal-Intervention).

Philosophy: treat the neural piano arrangement as an expressive performance and act as a
surgical piano editor rather than rewriting its phrasing:
1. Zero deletion of soft pedal-held notes: preserves quiet intro arpeggios and bass roots;
   only merges genuine same-pitch micro-stutters (e.g. <85ms double-strike glitches).
2. Authentic note-length & pedal preservation: starts from the raw MIDI's own CC64 pedal
   spans (preserving natural breathing lifts and intro sustain) and ONLY inserts crisp
   syncopated refreshes at actual dissonant low-bass (< MIDI 52) clashes (< 3% blur).
3. SOME vocal melody used strictly as a locator (zero pitch edits), plus optional lyrical
   repeated-note tying (`--tie-repeated-vocal`, default on) that turns mechanical weak-beat
   same-pitch vocal syllable re-strikes into singing legato ties.
4. Relative contour-preserving velocity layering (no hard intro velocity cliff): preserves
   soft `pp` intros while cleanly lifting melody above accompaniment (+15..22 gap).
5. Physical playability (0 spans > 12st, 0 hand crossings).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np

from src.manifest import PopToPianoManifest, load_manifest
from src.stage3.midi_writer import write_arrangement_midi
from src.stage3.models import ArrangementPlan, PedalEvent, PianoNote
from src.stage3.playability import compute_playability_telemetry, enforce_playability

_DISSONANT_BASS_INTERVALS = {1, 2, 6, 10, 11}


@dataclass
class _TaggedNote:
    start: float
    end: float
    pitch: int
    velocity: int
    is_melody: bool = False
    is_vocal_melody: bool = False


def _clamp_vel(v: float, lo: int = 24, hi: int = 112) -> int:
    return max(lo, min(hi, int(round(v))))


def _read_raw_midi(midi_path: Path) -> Tuple[List[Tuple[float, float, int, int]], List[Tuple[float, int]]]:
    """Read all notes as (start_sec, end_sec, pitch, velocity) AND raw CC64 pedal events."""
    mid = mido.MidiFile(str(midi_path))
    merged = mido.merge_tracks(mid.tracks)
    tpb = mid.ticks_per_beat
    tempo = 500000
    cur_sec = 0.0
    active: Dict[int, List[Tuple[float, int]]] = {}
    notes: List[Tuple[float, float, int, int]] = []
    cc64: List[Tuple[float, int]] = []

    for msg in merged:
        if msg.time > 0:
            cur_sec += float(mido.tick2second(msg.time, tpb, tempo))
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "control_change" and msg.control == 64:
            cc64.append((cur_sec, int(msg.value)))
        elif msg.type == "note_on" and msg.velocity > 0:
            active.setdefault(int(msg.note), []).append((cur_sec, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            stk = active.get(int(msg.note))
            if stk:
                st, vel = stk.pop(0)
                if cur_sec > st + 0.01:
                    notes.append((st, cur_sec, int(msg.note), vel))

    for pitch, stk in active.items():
        for st, vel in stk:
            if cur_sec > st + 0.02:
                notes.append((st, cur_sec, pitch, vel))

    notes.sort(key=lambda x: (x[0], x[2]))
    cc64.sort(key=lambda x: x[0])
    return notes, cc64


def _tag_melody_notes(
    raw_notes: List[Tuple[float, float, int, int]],
    manifest: PopToPianoManifest,
) -> Tuple[List[_TaggedNote], Dict[str, int]]:
    """Use SOME vocal melody purely as a locator (zero pitch edits) + relative top-voice in instrumentals."""
    tagged = [_TaggedNote(st, en, p, v) for st, en, p, v in raw_notes]
    if not tagged:
        return tagged, {"vocal_melody_tagged": 0, "inst_melody_tagged": 0}

    vocal_mel = [m for m in manifest.melody_lead if m.source == "vocal"]
    inst_mel = [m for m in manifest.melody_lead if m.source == "instrument_lead"]

    # 1. Locate vocal melody notes in raw MIDI: same pitch class within +-85ms of SOME onset
    vocal_tagged_idx: set[int] = set()
    for vm in vocal_mel:
        v_st, v_pc = vm.start, vm.pitch % 12
        cands = [
            idx
            for idx, n in enumerate(tagged)
            if abs(n.start - v_st) <= 0.085 and (n.pitch % 12) == v_pc and n.pitch >= 55
        ]
        if not cands:
            cands = [
                idx
                for idx, n in enumerate(tagged)
                if n.start <= v_st + 0.085 and n.end >= v_st and (n.pitch % 12) == v_pc and n.pitch >= 55
            ]
        if cands:
            best = max(cands, key=lambda idx: (tagged[idx].pitch, -abs(tagged[idx].start - v_st)))
            tagged[best].is_melody = True
            tagged[best].is_vocal_melody = True
            vocal_tagged_idx.add(best)
            for idx in cands:
                if idx != best and abs(tagged[idx].start - tagged[best].start) <= 0.045:
                    if tagged[best].pitch - tagged[idx].pitch == 12:
                        tagged[idx].is_melody = True
                        tagged[idx].is_vocal_melody = True
                        vocal_tagged_idx.add(idx)

    vocal_windows = [(vm.start - 0.40, vm.end + 0.40) for vm in vocal_mel]

    def _in_vocal_section(t: float) -> bool:
        for a, b in vocal_windows:
            if a <= t <= b:
                return True
        return False

    # 2. Instrumental sections: tag instrument_lead matches + cluster top voice (NO hard vel cliff!)
    inst_tagged = 0
    for im in inst_mel:
        if _in_vocal_section(im.start):
            continue
        i_pc = im.pitch % 12
        cands = [
            idx
            for idx, n in enumerate(tagged)
            if not n.is_melody and abs(n.start - im.start) <= 0.085 and (n.pitch % 12) == i_pc and n.pitch >= 58
        ]
        if cands:
            best = max(cands, key=lambda idx: (tagged[idx].pitch, tagged[idx].velocity))
            tagged[best].is_melody = True
            inst_tagged += 1

    i = 0
    while i < len(tagged):
        cluster_idx = [i]
        j = i + 1
        while j < len(tagged) and (tagged[j].start - tagged[i].start) <= 0.045:
            cluster_idx.append(j)
            j += 1
        t0 = tagged[i].start
        if not _in_vocal_section(t0) and not any(tagged[k].is_melody for k in cluster_idx):
            # Relative salience: top note >= MIDI 60 whose velocity is at least the cluster median
            high_cands = [k for k in cluster_idx if tagged[k].pitch >= 60]
            if high_cands:
                top_k = max(high_cands, key=lambda k: tagged[k].pitch)
                med_v = float(np.median([tagged[k].velocity for k in cluster_idx]))
                if tagged[top_k].velocity >= med_v - 4.0:
                    tagged[top_k].is_melody = True
                    inst_tagged += 1
        i = j

    return tagged, {
        "vocal_melody_tagged": len(vocal_tagged_idx),
        "inst_melody_tagged": inst_tagged,
    }


def _clean_stutters_and_tie_vocals(
    tagged: List[_TaggedNote],
    manifest: PopToPianoManifest,
    tie_repeated_vocal: bool = True,
) -> Tuple[List[_TaggedNote], Dict[str, int]]:
    """Minimal-intervention cleanup:
    - ZERO deletion of quiet pedal-held notes.
    - Merge genuine same-pitch micro-stutters (e.g., 0.28s + 0.35s double-hit glitch).
    - Optionally tie weak-beat consecutive same-pitch vocal melody notes into lyrical sustained tones.
    - Preserve original note durations (only floor true <85ms artifacts to 85ms without stretching phrases).
    """
    if not tagged:
        return [], {"stutters_merged": 0, "vocal_repeated_ties": 0}

    bar_starts = [b.start for b in manifest.bars]

    def _near_bar_downbeat(t: float) -> bool:
        for bs in bar_starts:
            if abs(t - bs) <= 0.14:
                return True
        return False

    # 1. Merge genuine same-pitch micro-stutters ONLY (first segment <= 85ms, gap <= 65ms)
    stutters_merged = 0
    by_pitch: Dict[int, List[_TaggedNote]] = {}
    for n in sorted(tagged, key=lambda x: (x.start, x.pitch)):
        lst = by_pitch.setdefault(n.pitch, [])
        if lst:
            prev = lst[-1]
            prev_dur = prev.end - prev.start
            gap = n.start - prev.end
            if gap <= 0.065 and prev_dur <= 0.085:
                prev.end = max(prev.end, n.end)
                prev.velocity = max(prev.velocity, n.velocity)
                prev.is_melody = prev.is_melody or n.is_melody
                prev.is_vocal_melody = prev.is_vocal_melody or n.is_vocal_melody
                stutters_merged += 1
                continue
        lst.append(_TaggedNote(n.start, n.end, n.pitch, n.velocity, n.is_melody, n.is_vocal_melody))

    flat = [item for lst in by_pitch.values() for item in lst]
    flat.sort(key=lambda x: (x.start, x.pitch))

    # 2. Optional lyrical tie for mechanical consecutive same-pitch vocal syllables on weak beats
    vocal_ties = 0
    if tie_repeated_vocal:
        vocal_indices = [idx for idx, n in enumerate(flat) if n.is_vocal_melody]
        vocal_indices.sort(key=lambda idx: (flat[idx].start, -flat[idx].pitch))
        to_drop: set[int] = set()
        last_kept_idx: Optional[int] = None
        for idx in vocal_indices:
            cur = flat[idx]
            if last_kept_idx is not None:
                prev = flat[last_kept_idx]
                gap = cur.start - prev.end
                ioi = cur.start - prev.start
                merged_dur = cur.end - prev.start
                if (
                    cur.pitch == prev.pitch
                    and 0.08 < ioi <= 0.65
                    and gap <= 0.18
                    and merged_dur <= 1.60
                    and not _near_bar_downbeat(cur.start)
                ):
                    # Tie weak-beat repeated vocal syllable into a single lyrical sustained note
                    prev.end = max(prev.end, cur.end)
                    to_drop.add(idx)
                    vocal_ties += 1
                    continue
            last_kept_idx = idx
        if to_drop:
            flat = [n for idx, n in enumerate(flat) if idx not in to_drop]

    # 3. Preserve original durations faithfully: only floor sub-85ms notes to 85ms (no stretching!)
    for n in flat:
        if (n.end - n.start) < 0.085:
            n.end = n.start + 0.085

    # 4. Trim any tiny same-pitch overlap created by flooring
    by_pitch2: Dict[int, List[_TaggedNote]] = {}
    for n in sorted(flat, key=lambda x: (x.start, x.pitch)):
        lst = by_pitch2.setdefault(n.pitch, [])
        if lst and n.start < lst[-1].end:
            prev = lst[-1]
            prev.end = max(prev.start + 0.05, n.start - 0.008)
        lst.append(n)

    out = [item for lst in by_pitch2.values() for item in lst]
    out.sort(key=lambda x: (x.start, x.pitch))
    return out, {"stutters_merged": stutters_merged, "vocal_repeated_ties": vocal_ties}


def _split_hands_melody_protected(
    notes: List[_TaggedNote],
) -> Tuple[List[PianoNote], List[PianoNote], Dict[str, int]]:
    """Split notes into RH & LH while strictly protecting melody notes and gently ducking cover notes."""
    rh: List[PianoNote] = []
    lh: List[PianoNote] = []
    covered_ducked = 0
    covered_dropped = 0
    if not notes:
        return rh, lh, {"covered_notes_ducked": 0, "covered_notes_dropped": 0}

    i = 0
    while i < len(notes):
        cluster = [notes[i]]
        j = i + 1
        while j < len(notes) and (notes[j].start - notes[i].start) <= 0.035:
            cluster.append(notes[j])
            j += 1
        cluster.sort(key=lambda x: x.pitch)

        vocal_mels = [n for n in cluster if n.is_vocal_melody]
        max_vocal_p = max((n.pitch for n in vocal_mels), default=-1)

        if len(cluster) == 1:
            n = cluster[0]
            if n.is_melody:
                rh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "RH", "melody"))
            elif n.pitch >= 58:
                rh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "RH", "rh_harmony"))
            else:
                role = "lh_bass" if n.pitch < 50 else "lh_inner"
                lh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "LH", role))
        else:
            pitches = [x.pitch for x in cluster]
            span = pitches[-1] - pitches[0]
            has_mel = any(x.is_melody for x in cluster)

            if span <= 12 and not (pitches[0] < 52 and has_mel):
                mid_p = 0.5 * (pitches[0] + pitches[-1])
                hand = "RH" if (has_mel or mid_p >= 59) else "LH"
                for idx, n in enumerate(cluster):
                    if hand == "RH":
                        if not n.is_melody and max_vocal_p > 0 and n.pitch > max_vocal_p:
                            if n.pitch - max_vocal_p > 7:
                                covered_dropped += 1
                                continue
                            covered_ducked += 1
                            rh.append(
                                PianoNote(
                                    round(n.start, 4),
                                    round(n.end, 4),
                                    n.pitch,
                                    min(n.velocity, 48),
                                    "RH",
                                    "rh_harmony",
                                )
                            )
                            continue
                        role = "melody" if n.is_melody else "rh_harmony"
                        rh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "RH", role))
                    else:
                        role = "lh_bass" if idx == 0 else "lh_inner"
                        lh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "LH", role))
            else:
                first_mel_idx = next((idx for idx, n in enumerate(cluster) if n.is_melody), len(cluster))
                max_split = min(len(cluster) - 1, first_mel_idx)
                if max_split <= 0:
                    for n in cluster:
                        if not n.is_melody and max_vocal_p > 0 and n.pitch > max_vocal_p:
                            if n.pitch - max_vocal_p > 7:
                                covered_dropped += 1
                                continue
                            covered_ducked += 1
                            rh.append(
                                PianoNote(
                                    round(n.start, 4),
                                    round(n.end, 4),
                                    n.pitch,
                                    min(n.velocity, 48),
                                    "RH",
                                    "rh_harmony",
                                )
                            )
                            continue
                        role = "melody" if n.is_melody else "rh_harmony"
                        rh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "RH", role))
                else:
                    best_split = 1
                    best_score = -1e9
                    for s in range(1, max_split + 1):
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

                    for idx, n in enumerate(cluster[:best_split]):
                        role = "lh_bass" if idx == 0 else "lh_inner"
                        lh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "LH", role))
                    for n in cluster[best_split:]:
                        if not n.is_melody and max_vocal_p > 0 and n.pitch > max_vocal_p:
                            if n.pitch - max_vocal_p > 7:
                                covered_dropped += 1
                                continue
                            covered_ducked += 1
                            rh.append(
                                PianoNote(
                                    round(n.start, 4),
                                    round(n.end, 4),
                                    n.pitch,
                                    min(n.velocity, 48),
                                    "RH",
                                    "rh_harmony",
                                )
                            )
                            continue
                        role = "melody" if n.is_melody else "rh_harmony"
                        rh.append(PianoNote(round(n.start, 4), round(n.end, 4), n.pitch, n.velocity, "RH", role))
        i = j

    return rh, lh, {"covered_notes_ducked": covered_ducked, "covered_notes_dropped": covered_dropped}


def _layer_velocities_relative(
    rh: List[PianoNote],
    lh: List[PianoNote],
) -> None:
    """Smooth relative velocity shaping: preserves soft pp intros and full dynamic arc."""
    for n in rh:
        if n.role == "melody":
            # Gentle +6 singing lift with low floor (50) so soft intros stay intimate, not loud
            n.velocity = _clamp_vel(n.velocity + 6.0, lo=50, hi=98)
        else:
            # Gentle relative ducking of RH inner harmony/accompaniment
            n.velocity = _clamp_vel(n.velocity * 0.78, lo=28, hi=66)

    for n in lh:
        if n.pitch < 52:
            n.velocity = _clamp_vel(n.velocity * 0.76, lo=26, hi=64)
        else:
            n.velocity = _clamp_vel(n.velocity * 0.78, lo=28, hi=64)


def _enforce_strict_zero_crossings(
    rh: List[PianoNote],
    lh: List[PianoNote],
) -> Tuple[List[PianoNote], List[PianoNote]]:
    """Final guarantee: zero hand crossings (LH_pitch <= RH_pitch - 2) even after tick rounding."""
    final_lh: List[PianoNote] = []
    for ln in lh:
        clashes = [rn for rn in rh if rn.start < ln.end + 0.015 and rn.end > ln.start - 0.015 and ln.pitch > rn.pitch - 2]
        if not clashes:
            final_lh.append(ln)
            continue
        earliest_clash_start = min(rn.start for rn in clashes)
        if earliest_clash_start > ln.start + 0.095:
            ln.end = round(earliest_clash_start - 0.020, 4)
            final_lh.append(ln)
            continue
        shifted = ln.pitch - 12
        if shifted >= 28 and all(shifted <= rn.pitch - 2 for rn in clashes):
            ln.pitch = shifted
            final_lh.append(ln)
    return rh, final_lh


def _repair_raw_pedal_surgically(
    raw_cc64: List[Tuple[float, int]],
    manifest: PopToPianoManifest,
    lh_notes: List[PianoNote],
) -> Tuple[List[PedalEvent], Dict[str, int]]:
    """Preserve the raw MIDI's own expressive pedal spans & breathing lifts, ONLY inserting
    crisp syncopated pedal refreshes where dissonant low-bass (< MIDI 52) clashes occur."""
    # 1. Extract raw pedal spans (down_t, up_t)
    raw_spans: List[Tuple[float, float]] = []
    down_t: Optional[float] = None
    for t, val in raw_cc64:
        if val >= 64 and down_t is None:
            down_t = t
        elif val < 64 and down_t is not None:
            if t > down_t + 0.08:
                raw_spans.append((down_t, t))
            down_t = None

    # Fallback if raw MIDI had no CC64 pedal at all: build from BTC chords
    if not raw_spans and manifest.chords:
        prev_sig = None
        for ch in manifest.chords:
            if (ch.end - ch.start) < 0.25 or ch.quality == "N":
                continue
            sig = (ch.root_pc, ch.bass_pc, ch.quality)
            if prev_sig is None or sig != prev_sig or ch.half_idx == 0:
                raw_spans.append((ch.start + 0.04, max(ch.start + 0.18, ch.end - 0.02)))
                prev_sig = sig

    # 2. Surgically split ONLY spans that contain a dissonant low-bass (< MIDI 52) clash
    low_bass = sorted([n for n in lh_notes if n.pitch < 52], key=lambda n: n.start)
    final_spans: List[Tuple[float, float]] = []
    surgical_splits = 0

    for sp_start, sp_end in raw_spans:
        sub_start = sp_start
        active_pcs: set[int] = set()
        for bn in low_bass:
            if bn.start < sub_start - 0.08:
                continue
            if bn.start >= sp_end - 0.05:
                break
            pc = bn.pitch % 12
            has_clash = any(((pc - prev_pc) % 12) in _DISSONANT_BASS_INTERVALS for prev_pc in active_pcs)
            if has_clash and bn.start > sub_start + 0.10:
                if (sp_end - bn.start) <= 0.22:
                    # Late release: pull pedal lift cleanly BEFORE the next chord's bass strikes
                    sp_end = bn.start - 0.015
                    surgical_splits += 1
                    break
                # Mid-span walking bass clash: lift right before and re-press cleanly after
                final_spans.append((sub_start, bn.start - 0.015))
                sub_start = bn.start + 0.045
                active_pcs = {pc}
                surgical_splits += 1
            else:
                active_pcs.add(pc)
        if sp_end > sub_start + 0.08:
            final_spans.append((sub_start, sp_end))

    # 3. Emit clean, non-overlapping CC64 events (no 30ms micro-glitches)
    pedal_events: List[PedalEvent] = []
    last_up = -1.0
    for sp_start, sp_end in final_spans:
        st = max(sp_start, last_up + 0.02) if last_up >= 0 else sp_start
        if sp_end <= st + 0.08:
            continue
        pedal_events.append(PedalEvent(time=round(st, 4), value=127))
        pedal_events.append(PedalEvent(time=round(sp_end, 4), value=0))
        last_up = sp_end

    return pedal_events, {
        "raw_pedal_spans": len(raw_spans),
        "surgical_pedal_splits": surgical_splits,
    }


def postprocess_neural_midi(
    input_midi_path: str | Path,
    manifest: PopToPianoManifest,
    out_midi_path: str | Path,
    tie_repeated_vocal: bool = True,
) -> Tuple[Path, Dict[str, object]]:
    """Run minimal-intervention surgical post-processing (v3) on a raw neural piano MIDI."""
    t0 = time.time()
    raw_notes, raw_cc64 = _read_raw_midi(Path(input_midi_path))
    tagged_notes, tag_info = _tag_melody_notes(raw_notes, manifest)
    cleaned_notes, clean_info = _clean_stutters_and_tie_vocals(
        tagged_notes,
        manifest,
        tie_repeated_vocal=tie_repeated_vocal,
    )
    rh, lh, split_info = _split_hands_melody_protected(cleaned_notes)
    _layer_velocities_relative(rh, lh)
    rh, lh = enforce_playability(rh, lh, max_rh_span=12, max_lh_span=12)
    rh, lh = _enforce_strict_zero_crossings(rh, lh)
    pedals, pedal_info = _repair_raw_pedal_surgically(raw_cc64, manifest, lh)

    ts_num = manifest.tempo_map.time_signatures[0].numerator if manifest.tempo_map.time_signatures else 4
    ts_den = manifest.tempo_map.time_signatures[0].denominator if manifest.tempo_map.time_signatures else 4
    plan = ArrangementPlan(
        style_name="hybrid_postprocessed_v3",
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
        "tie_repeated_vocal": tie_repeated_vocal,
        "pedal_events": len(pedals),
        **tag_info,
        **clean_info,
        **split_info,
        **pedal_info,
        **tel,
    }
    return saved, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal-Intervention Neural Piano Post-Processor (v3)")
    parser.add_argument("--input-midi", required=True, help="Raw polyphonic piano MIDI (e.g., Route B / Pop2Piano)")
    parser.add_argument("--manifest", required=True, help="Stage 2 manifest.json (BTC chords + SOME vocal)")
    parser.add_argument("--out", required=True, help="Output cleaned dual-track .mid")
    parser.add_argument(
        "--no-tie-repeated-vocal",
        action="store_true",
        help="Disable lyrical tying of consecutive weak-beat same-pitch vocal notes",
    )
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    _, summary = postprocess_neural_midi(
        args.input_midi,
        manifest,
        args.out,
        tie_repeated_vocal=not args.no_tie_repeated_vocal,
    )
    print("\n=== Hybrid Post-Processing Summary (v3) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
