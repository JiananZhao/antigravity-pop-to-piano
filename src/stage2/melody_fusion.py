"""Stage 2.3: Dual-track melody fusion (Vocal + Instrument Lead Skyline/Viterbi).

v2.1 upgrades:
- Vocal RMS activity gate: rejects Demucs piano-bleed ghost notes during instrumental intros/outros.
- Harmonic outlier rejection: drops isolated brief octave/overtone spikes (>14st).
- Same-pitch stutter merging: merges vibrato-split fragments of the same pitch (gap <= 120ms).
- Soft 16th-note beat-grid quantization: tightens rhythmic alignment while preserving human feel.
- Legato phrasing extension: extends melody note durations smoothly to next onset within a phrase.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.features_schema import RawNoteEvent
from src.manifest import BarInfo, ChordEvent, MelodyNote, VocalRest


def _filter_vocal_bleed(
    notes: List[RawNoteEvent],
    frame_times: Optional[np.ndarray],
    voc_rms: Optional[np.ndarray],
    other_rms: Optional[np.ndarray],
) -> List[RawNoteEvent]:
    """Reject ghost vocal notes transcribed from piano/instrument bleed in quiet vocal frames."""
    if frame_times is None or voc_rms is None or len(frame_times) == 0:
        return notes
    voc_p90 = float(np.percentile(voc_rms, 90))
    if voc_p90 < 1e-5:
        return []
    abs_gate = max(1e-4, voc_p90 * 0.18)

    kept: List[RawNoteEvent] = []
    for n in notes:
        i0 = int(np.searchsorted(frame_times, n.start))
        i1 = int(np.searchsorted(frame_times, n.end))
        if i1 <= i0:
            i1 = min(len(frame_times), i0 + 1)
        seg_v = voc_rms[i0:i1]
        if len(seg_v) == 0:
            continue
        v_med = float(np.median(seg_v))
        if v_med < abs_gate:
            continue
        if other_rms is not None:
            o_med = float(np.median(other_rms[i0:i1]))
            # If vocal stem energy is overwhelmed by `other` (piano bleed), require much higher vocal confidence
            if v_med < 0.35 * o_med and n.confidence < 0.72:
                continue
        kept.append(n)
    return kept


def _clean_monophonic_vocal(notes: List[RawNoteEvent], min_dur: float = 0.06) -> List[RawNoteEvent]:
    """Keep strongest/highest vocal line, remove glitches & overtone spikes, merge same-pitch stutters."""
    filtered = [
        n for n in notes
        if (n.end - n.start) >= min_dur and 48 <= n.pitch <= 88 and n.confidence >= 0.28
    ]
    if not filtered:
        return []
    filtered.sort(key=lambda n: (n.start, -n.confidence, -n.pitch))

    # Group near-simultaneous onsets (within 60ms) and keep the best candidate
    dedup: List[RawNoteEvent] = []
    for n in filtered:
        if dedup and abs(n.start - dedup[-1].start) < 0.06:
            prev = dedup[-1]
            if n.confidence > prev.confidence + 0.08 or (
                abs(n.confidence - prev.confidence) <= 0.08 and n.pitch > prev.pitch
            ):
                dedup[-1] = n
        else:
            dedup.append(n)

    # Reject isolated brief harmonic/overtone spikes (>14st jump from both neighbors, dur < 0.25s)
    if len(dedup) >= 3:
        cleaned: List[RawNoteEvent] = [dedup[0]]
        for i in range(1, len(dedup) - 1):
            cur = dedup[i]
            prev_p = cleaned[-1].pitch
            next_p = dedup[i + 1].pitch
            dur = cur.end - cur.start
            if dur < 0.25 and abs(cur.pitch - prev_p) > 14 and abs(cur.pitch - next_p) > 14:
                continue
            cleaned.append(cur)
        cleaned.append(dedup[-1])
        dedup = cleaned

    # Merge same-pitch vibrato stutters (gap <= 120ms and at least one piece is short)
    merged: List[RawNoteEvent] = []
    for n in dedup:
        if (
            merged
            and n.pitch == merged[-1].pitch
            and (n.start - merged[-1].end) <= 0.12
            and ((n.end - n.start) <= 0.24 or (merged[-1].end - merged[-1].start) <= 0.24)
        ):
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={
                    "end": round(max(prev.end, n.end), 4),
                    "confidence": round(max(prev.confidence, n.confidence), 4),
                }
            )
        else:
            merged.append(n)

    # Trim overlaps so vocal line is strictly monophonic
    mono: List[RawNoteEvent] = []
    for n in merged:
        if mono and n.start < mono[-1].end:
            prev = mono[-1]
            new_end = max(prev.start + 0.05, n.start - 0.005)
            if new_end > prev.start:
                mono[-1] = prev.model_copy(update={"end": round(new_end, 4)})
        mono.append(n)
    return mono


def _chord_pcs_at(t: float, chords: Optional[List[ChordEvent]]) -> Optional[set[int]]:
    if not chords:
        return None
    for ch in chords:
        if ch.start <= t < ch.end:
            return set(ch.pitch_classes) if ch.pitch_classes else None
    return None


def _extract_instrument_lead_viterbi(
    other_notes: List[RawNoteEvent],
    min_pitch: int = 60,
    max_pitch: int = 84,
    min_dur: float = 0.14,
    chords: Optional[List[ChordEvent]] = None,
) -> List[RawNoteEvent]:
    """Extract a smooth, melodic single-line instrument lead from polyphonic `other` notes.

    v2.1.1 upgrades:
    - Tighter melodic register (C4..C6 = MIDI 60..84) and min_dur >= 0.14s to reject arpeggio fragments.
    - Strong large-leap penalty (> 7st heavily penalized) so Viterbi stays on one coherent voice.
    - Active chord-tone preference + post-pass isolated leap outlier pruning.
    """
    cands = [
        n for n in other_notes
        if (n.end - n.start) >= min_dur and min_pitch <= n.pitch <= max_pitch and n.confidence >= 0.34
    ]
    if not cands:
        # Relax slightly for very quiet/short synthetic test clips
        cands = [
            n for n in other_notes
            if (n.end - n.start) >= 0.08 and 55 <= n.pitch <= 88 and n.confidence >= 0.28
        ]
    if not cands:
        return []
    cands.sort(key=lambda n: (n.start, -n.pitch))

    slices: List[List[RawNoteEvent]] = []
    for n in cands:
        if not slices or (n.start - slices[-1][0].start) > 0.09:
            slices.append([n])
        else:
            if len(slices[-1]) < 6:
                slices[-1].append(n)

    n_slices = len(slices)
    dp: List[List[float]] = []
    back: List[List[int]] = []

    for i, sl in enumerate(slices):
        max_p = max(x.pitch for x in sl)
        scores_i: List[float] = []
        back_i: List[int] = []
        for j, note in enumerate(sl):
            dur = note.end - note.start
            skyline_bonus = 0.45 if note.pitch == max_p else -0.06 * (max_p - note.pitch)
            reg_penalty = 0.0 if 62 <= note.pitch <= 81 else -0.25
            dur_bonus = min(0.45, 0.55 * dur)
            cpcs = _chord_pcs_at(note.start, chords)
            chord_bonus = 0.55 if (cpcs is not None and (note.pitch % 12) in cpcs) else 0.0
            emit = skyline_bonus + 1.15 * note.confidence + dur_bonus + chord_bonus + reg_penalty

            if i == 0:
                scores_i.append(emit)
                back_i.append(-1)
            else:
                prev_sl = slices[i - 1]
                best_val = -1e9
                best_k = 0
                for k, prev_n in enumerate(prev_sl):
                    gap = note.start - prev_n.end
                    interval = abs(note.pitch - prev_n.pitch)
                    if gap < 2.2:
                        if interval <= 4:
                            trans = 0.45
                        elif interval <= 7:
                            trans = 0.10 - 0.12 * (interval - 4)
                        elif interval <= 9:
                            trans = -0.65 - 0.35 * (interval - 7)
                        else:
                            trans = -2.20 - 0.55 * (interval - 9)
                    else:
                        trans = -0.10 * max(0, interval - 7)
                    val = dp[i - 1][k] + trans + emit
                    if val > best_val:
                        best_val = val
                        best_k = k
                scores_i.append(best_val)
                back_i.append(best_k)
        dp.append(scores_i)
        back.append(back_i)

    chosen: List[RawNoteEvent] = []
    cur = int(np.argmax(dp[-1]))
    for i in range(n_slices - 1, -1, -1):
        chosen.append(slices[i][cur])
        cur = back[i][cur]
    chosen.reverse()

    # Post-pass 1: Drop isolated spike notes jumping > 9st from both neighbors
    if len(chosen) >= 3:
        pruned: List[RawNoteEvent] = [chosen[0]]
        for idx in range(1, len(chosen) - 1):
            cur_n = chosen[idx]
            prev_p = pruned[-1].pitch
            next_p = chosen[idx + 1].pitch
            if (
                abs(cur_n.pitch - prev_p) > 9
                and abs(cur_n.pitch - next_p) > 9
                and (cur_n.end - cur_n.start) < 0.45
            ):
                continue
            pruned.append(cur_n)
        pruned.append(chosen[-1])
        chosen = pruned

    # Post-pass 2: Fold any remaining > 9st sudden voice-switch back by 1 octave when valid
    smoothed: List[RawNoteEvent] = []
    for n in chosen:
        if smoothed and (n.start - smoothed[-1].end) < 1.2:
            diff = n.pitch - smoothed[-1].pitch
            if diff > 9 and (n.pitch - 12) >= min_pitch:
                n = n.model_copy(update={"pitch": n.pitch - 12})
            elif diff < -9 and (n.pitch + 12) <= max_pitch:
                n = n.model_copy(update={"pitch": n.pitch + 12})
        smoothed.append(n)

    # Merge same-pitch stutters in instrumental lead (gap <= 100ms)
    merged: List[RawNoteEvent] = []
    for n in smoothed:
        if (
            merged
            and n.pitch == merged[-1].pitch
            and (n.start - merged[-1].end) <= 0.10
            and (n.end - n.start) <= 0.25
        ):
            prev = merged[-1]
            merged[-1] = prev.model_copy(update={"end": round(max(prev.end, n.end), 4)})
        else:
            merged.append(n)

    mono: List[RawNoteEvent] = []
    for n in merged:
        if mono and n.start < mono[-1].end:
            prev = mono[-1]
            new_end = max(prev.start + 0.05, n.start - 0.005)
            if new_end > prev.start:
                mono[-1] = prev.model_copy(update={"end": round(new_end, 4)})
        mono.append(n)
    return mono


def _maybe_reuse_chorus_melody_for_instrumental(
    inst_notes: List[RawNoteEvent],
    vocal_notes: List[RawNoteEvent],
    chords: Optional[List[ChordEvent]],
    bars: Optional[List[BarInfo]],
) -> List[RawNoteEvent]:
    """When a post-intro instrumental section (>=4 bars) matches the chorus chord progression (>=80%),
    reuse the clean chorus vocal melody if the raw instrumental extraction is still choppy."""
    if not chords or not bars or len(vocal_notes) < 20 or len(bars) < 16:
        return inst_notes

    # Map each bar to whether it has vocal activity
    bar_has_voc = {
        b.bar_idx: any(v.start < b.end and v.end > b.start for v in vocal_notes)
        for b in bars
    }
    # Find highest-energy vocal chorus window (8 consecutive vocal bars, preferring energy_tier >= 2)
    chorus_bar_start: Optional[int] = None
    best_chorus_score = -1.0
    win_bars = 8
    for i in range(len(bars) - win_bars + 1):
        seg = bars[i : i + win_bars]
        if all(bar_has_voc.get(b.bar_idx, False) for b in seg):
            sc = sum(b.energy_tier for b in seg) / float(win_bars)
            if sc > best_chorus_score:
                best_chorus_score = sc
                chorus_bar_start = seg[0].bar_idx

    if chorus_bar_start is None:
        return inst_notes

    chorus_slots = [c for c in chords if chorus_bar_start <= c.bar_idx < chorus_bar_start + win_bars]
    if len(chorus_slots) < 8:
        return inst_notes
    chorus_roots = [c.root_pc for c in chorus_slots]
    chorus_t0 = chorus_slots[0].start
    chorus_t1 = chorus_slots[-1].end
    chorus_dur = max(0.5, chorus_t1 - chorus_t0)
    chorus_voc = [v for v in vocal_notes if v.start >= chorus_t0 - 0.05 and v.end <= chorus_t1 + 0.05]
    if len(chorus_voc) < 8:
        return inst_notes

    # Find contiguous non-vocal runs after bar 8 (never spoil the intro!)
    out_notes = list(inst_notes)
    non_voc_runs: List[Tuple[int, int]] = []
    run_st: Optional[int] = None
    for b in bars:
        if b.bar_idx < 8:
            continue
        if not bar_has_voc.get(b.bar_idx, False):
            if run_st is None:
                run_st = b.bar_idx
        else:
            if run_st is not None and (b.bar_idx - run_st) >= 4:
                non_voc_runs.append((run_st, b.bar_idx - 1))
            run_st = None
    if run_st is not None and (bars[-1].bar_idx - run_st + 1) >= 4:
        non_voc_runs.append((run_st, bars[-1].bar_idx))

    for r_st, r_en in non_voc_runs:
        cur_b = r_st
        while cur_b + 3 <= r_en:
            seg_len = min(win_bars, r_en - cur_b + 1)
            seg_slots = [c for c in chords if cur_b <= c.bar_idx < cur_b + seg_len]
            if len(seg_slots) < 8:
                break
            seg_roots = [c.root_pc for c in seg_slots]
            cmp_len = min(len(seg_roots), len(chorus_roots))
            match_rate = sum(1 for a, b in zip(seg_roots[:cmp_len], chorus_roots[:cmp_len]) if a == b) / float(cmp_len)
            if match_rate >= 0.80:
                seg_t0 = seg_slots[0].start
                seg_t1 = seg_slots[-1].end
                seg_dur = max(0.5, seg_t1 - seg_t0)
                # Replace raw instrumental notes in this window with scaled chorus vocal melody
                out_notes = [n for n in out_notes if not (n.start >= seg_t0 - 0.05 and n.start < seg_t1)]
                src_span = chorus_slots[cmp_len - 1].end - chorus_t0
                scale = seg_dur / max(0.5, src_span)
                for v in chorus_voc:
                    if v.start >= chorus_t0 + src_span:
                        continue
                    ns = seg_t0 + (v.start - chorus_t0) * scale
                    ne = seg_t0 + (min(v.end, chorus_t0 + src_span) - chorus_t0) * scale
                    if ne - ns >= 0.08:
                        out_notes.append(
                            RawNoteEvent(
                                start=round(ns, 4),
                                end=round(ne, 4),
                                pitch=v.pitch,
                                velocity=round(float(v.velocity or 0.65) * 0.92, 4),
                                confidence=round(v.confidence, 4),
                            )
                        )
                cur_b += seg_len
            else:
                cur_b += 2

    out_notes.sort(key=lambda n: (n.start, -n.pitch))
    return out_notes


def _build_16th_grid(beats_sec: Optional[List[float]], beat_sec: float, max_time: float) -> np.ndarray:
    """Build 16th-note subdivision timestamps from stabilized beats."""
    if beats_sec and len(beats_sec) >= 2:
        pts: List[float] = []
        for i in range(len(beats_sec) - 1):
            b0, b1 = beats_sec[i], beats_sec[i + 1]
            for s in range(4):
                pts.append(b0 + (b1 - b0) * (s / 4.0))
        pts.append(beats_sec[-1])
        return np.array(pts, dtype=np.float64)
    step = beat_sec / 4.0
    return np.arange(0.0, max_time + step, step, dtype=np.float64)


def _quantize_and_legato(
    melody: List[MelodyNote],
    beats_sec: Optional[List[float]],
    beat_sec: float,
) -> List[MelodyNote]:
    """Softly quantize note onsets to 16th-note grid and extend in-phrase notes for piano legato."""
    if not melody:
        return melody

    max_t = max(m.end for m in melody)
    grid = _build_16th_grid(beats_sec, beat_sec, max_t)
    snap_tol = min(0.095, 0.35 * (beat_sec / 4.0) * 2.0)

    # 1. Soft onset quantization (75% pull toward nearest 16th-note grid point)
    snapped: List[MelodyNote] = []
    for m in melody:
        dur = max(0.06, m.end - m.start)
        idx = int(np.searchsorted(grid, m.start))
        best_g = m.start
        best_d = 1e9
        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < len(grid):
                d = abs(float(grid[cand_i]) - m.start)
                if d < best_d:
                    best_d = d
                    best_g = float(grid[cand_i])
        new_st = m.start + 0.75 * (best_g - m.start) if best_d <= snap_tol else m.start
        new_st = max(0.0, new_st)
        snapped.append(m.model_copy(update={"start": round(new_st, 4), "end": round(new_st + dur, 4)}))

    snapped.sort(key=lambda m: (m.start, -m.pitch))

    # 2. Enforce strict monophony + legato phrasing within each phrase
    legato_gap_max = min(0.65, 0.85 * beat_sec)
    max_sustain = 3.2 * beat_sec

    out: List[MelodyNote] = []
    for i, m in enumerate(snapped):
        st, en = m.start, m.end
        if out and st < out[-1].end:
            prev = out[-1]
            trimmed = max(prev.start + 0.05, st - 0.008)
            if trimmed > prev.start:
                out[-1] = prev.model_copy(update={"end": round(trimmed, 4)})
            if st < out[-1].start + 0.03:
                # Duplicate onset after snap: keep higher-confidence / higher pitch
                if m.confidence > out[-1].confidence:
                    out[-1] = m
                continue
        out.append(m.model_copy(update={"start": round(st, 4), "end": round(en, 4)}))

    # Extend in-phrase notes cleanly to next onset (piano legato)
    for i in range(len(out) - 1):
        cur = out[i]
        nxt = out[i + 1]
        if cur.phrase_id == nxt.phrase_id and not cur.ornament:
            gap = nxt.start - cur.end
            if 0.01 < gap <= legato_gap_max:
                target_end = min(nxt.start - 0.015, cur.start + max_sustain)
                if target_end > cur.end:
                    out[i] = cur.model_copy(update={"end": round(target_end, 4)})
        # Ensure phrase-final notes don't cut off abruptly at 0.15s
        elif cur.phrase_id != nxt.phrase_id and (cur.end - cur.start) < 0.35 * beat_sec:
            target_end = min(nxt.start - 0.12, cur.start + 0.55 * beat_sec)
            if target_end > cur.end:
                out[i] = cur.model_copy(update={"end": round(target_end, 4)})

    return out


def fuse_dual_melody(
    vocal_raw_notes: List[RawNoteEvent],
    other_raw_notes: List[RawNoteEvent],
    primary_bpm: float,
    vocal_handoff_margin_sec: float = 0.35,
    beats_sec: Optional[List[float]] = None,
    frame_times: Optional[np.ndarray] = None,
    voc_rms: Optional[np.ndarray] = None,
    other_rms: Optional[np.ndarray] = None,
    chords: Optional[List[ChordEvent]] = None,
    bars: Optional[List[BarInfo]] = None,
) -> Tuple[List[MelodyNote], List[VocalRest]]:
    """Fuse cleaned vocal notes with instrument lead during non-vocal passages."""
    gated_vocal = _filter_vocal_bleed(vocal_raw_notes, frame_times, voc_rms, other_rms)
    vocal = _clean_monophonic_vocal(gated_vocal)
    inst = _extract_instrument_lead_viterbi(other_raw_notes, chords=chords)
    inst = _maybe_reuse_chorus_melody_for_instrumental(inst, vocal, chords=chords, bars=bars)

    beat_sec = 60.0 / max(primary_bpm, 30.0)

    # Build vocal-occupied intervals (merge vocal notes separated by < 1.5 beats into vocal phrases)
    vocal_spans: List[Tuple[float, float]] = []
    phrase_gap = max(0.8, 1.5 * beat_sec)
    for n in vocal:
        if vocal_spans and (n.start - vocal_spans[-1][1]) <= phrase_gap:
            vocal_spans[-1] = (vocal_spans[-1][0], max(vocal_spans[-1][1], n.end))
        else:
            vocal_spans.append((n.start, n.end))

    def _overlaps_vocal(st: float, en: float) -> bool:
        for vs, ve in vocal_spans:
            if st < (ve + vocal_handoff_margin_sec) and en > (vs - vocal_handoff_margin_sec):
                return True
        return False

    combined: List[Tuple[RawNoteEvent, str]] = [(n, "vocal") for n in vocal]
    for n in inst:
        if not _overlaps_vocal(n.start, n.end):
            combined.append((n, "instrument_lead"))

    combined.sort(key=lambda pair: (pair[0].start, 0 if pair[1] == "vocal" else 1))

    melody: List[MelodyNote] = []
    phrase_id = 0
    for idx, (n, src) in enumerate(combined):
        st, en = n.start, n.end
        if melody:
            prev = melody[-1]
            if st < prev.end:
                trimmed = max(prev.start + 0.04, st - 0.005)
                if trimmed > prev.start:
                    melody[-1] = prev.model_copy(update={"end": round(trimmed, 4)})
            if (st - melody[-1].end) >= phrase_gap or src != melody[-1].source:
                phrase_id += 1

        dur = en - st
        next_start = combined[idx + 1][0].start if idx + 1 < len(combined) else 1e9
        is_ornament = bool(dur < 0.085 and (next_start - en) < 0.06)

        melody.append(
            MelodyNote(
                start=round(st, 4),
                end=round(en, 4),
                pitch=int(n.pitch),
                velocity_hint=round(float(n.velocity if n.velocity is not None else n.confidence), 4),
                confidence=round(float(n.confidence), 4),
                source=src,  # type: ignore[arg-type]
                phrase_id=phrase_id,
                ornament=is_ornament,
            )
        )

    melody = _quantize_and_legato(melody, beats_sec=beats_sec, beat_sec=beat_sec)

    vocal_rests: List[VocalRest] = []
    for i in range(len(vocal_spans) - 1):
        rest_st = vocal_spans[i][1]
        rest_en = vocal_spans[i + 1][0]
        dur_beats = (rest_en - rest_st) / beat_sec
        if dur_beats >= 2.0:
            nxt = next((n.pitch for n in vocal if n.start >= rest_en - 0.05), None)
            vocal_rests.append(
                VocalRest(
                    start=round(rest_st, 4),
                    end=round(rest_en, 4),
                    duration_beats=round(dur_beats, 2),
                    next_target_pitch=nxt,
                )
            )

    return melody, vocal_rests
