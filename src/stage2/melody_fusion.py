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
from src.manifest import MelodyNote, VocalRest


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

    mono: List[RawNoteEvent] = []
    for n in merged:
        if mono and n.start < mono[-1].end:
            prev = mono[-1]
            new_end = max(prev.start + 0.05, n.start - 0.005)
            if new_end > prev.start:
                mono[-1] = prev.model_copy(update={"end": round(new_end, 4)})
        mono.append(n)
    return mono


def _extract_instrument_lead_viterbi(
    other_notes: List[RawNoteEvent],
    min_pitch: int = 55,
    max_pitch: int = 91,
    min_dur: float = 0.07,
) -> List[RawNoteEvent]:
    """Extract a coherent single-line instrument melody from polyphonic `other` notes."""
    cands = [
        n for n in other_notes
        if (n.end - n.start) >= min_dur and min_pitch <= n.pitch <= max_pitch and n.confidence >= 0.30
    ]
    if not cands:
        return []
    cands.sort(key=lambda n: (n.start, -n.pitch))

    slices: List[List[RawNoteEvent]] = []
    for n in cands:
        if not slices or (n.start - slices[-1][0].start) > 0.08:
            slices.append([n])
        else:
            if len(slices[-1]) < 4:
                slices[-1].append(n)

    n_slices = len(slices)
    dp: List[List[float]] = []
    back: List[List[int]] = []

    for i, sl in enumerate(slices):
        max_p = max(x.pitch for x in sl)
        scores_i: List[float] = []
        back_i: List[int] = []
        for j, note in enumerate(sl):
            skyline_bonus = 1.2 if note.pitch == max_p else -0.12 * (max_p - note.pitch)
            reg_penalty = 0.0 if 60 <= note.pitch <= 86 else -0.4
            emit = skyline_bonus + 1.5 * note.confidence + reg_penalty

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
                    if gap < 2.0:
                        if interval <= 5:
                            trans = 0.3
                        elif interval <= 12:
                            trans = -0.08 * (interval - 5)
                        else:
                            trans = -0.56 - 0.25 * (interval - 12)
                    else:
                        trans = 0.0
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

    mono: List[RawNoteEvent] = []
    for n in chosen:
        if mono and n.start < mono[-1].end:
            prev = mono[-1]
            new_end = max(prev.start + 0.05, n.start - 0.005)
            if new_end > prev.start:
                mono[-1] = prev.model_copy(update={"end": round(new_end, 4)})
        mono.append(n)
    return mono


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
                if m.confidence > out[-1].confidence:
                    out[-1] = m
                continue
        out.append(m.model_copy(update={"start": round(st, 4), "end": round(en, 4)}))

    for i in range(len(out) - 1):
        cur = out[i]
        nxt = out[i + 1]
        if cur.phrase_id == nxt.phrase_id and not cur.ornament:
            gap = nxt.start - cur.end
            if 0.01 < gap <= legato_gap_max:
                target_end = min(nxt.start - 0.015, cur.start + max_sustain)
                if target_end > cur.end:
                    out[i] = cur.model_copy(update={"end": round(target_end, 4)})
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
) -> Tuple[List[MelodyNote], List[VocalRest]]:
    """Fuse cleaned vocal notes with instrument lead during non-vocal passages."""
    gated_vocal = _filter_vocal_bleed(vocal_raw_notes, frame_times, voc_rms, other_rms)
    vocal = _clean_monophonic_vocal(gated_vocal)
    inst = _extract_instrument_lead_viterbi(other_raw_notes)

    beat_sec = 60.0 / max(primary_bpm, 30.0)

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
