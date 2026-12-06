"""Stage 2.3: Dual-track melody fusion (Vocal + Instrument Lead Skyline/Viterbi).

Combines vocal notes (`some_raw_notes`) with instrument lead notes extracted from
`basic_pitch_other_notes` via Skyline + continuity Viterbi so that:
- Vocal phrases always take priority when vocals are active.
- Intros, interludes, and instrumental climaxes seamlessly hand off to the
  highest coherent melodic line in the `other` stem (eliminating silent RH gaps).
- Phrase boundaries, grace-note `ornament` tags, and `vocal_rests` are annotated.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.features_schema import RawNoteEvent
from src.manifest import MelodyNote, VocalRest


def _clean_monophonic_vocal(notes: List[RawNoteEvent], min_dur: float = 0.06) -> List[RawNoteEvent]:
    """Keep strongest/highest vocal line, remove ultra-short glitches, resolve overlaps."""
    filtered = [
        n for n in notes
        if (n.end - n.start) >= min_dur and 48 <= n.pitch <= 91 and n.confidence >= 0.25
    ]
    if not filtered:
        return []
    filtered.sort(key=lambda n: (n.start, -n.confidence, -n.pitch))

    # Group near-simultaneous onsets (within 60ms) and keep the best candidate
    dedup: List[RawNoteEvent] = []
    for n in filtered:
        if dedup and abs(n.start - dedup[-1].start) < 0.06:
            # Prefer higher confidence, tie-break by proximity to previous pitch
            prev = dedup[-1]
            if n.confidence > prev.confidence + 0.08 or (
                abs(n.confidence - prev.confidence) <= 0.08 and n.pitch > prev.pitch
            ):
                dedup[-1] = n
        else:
            dedup.append(n)

    # Trim overlaps so vocal line is strictly monophonic
    mono: List[RawNoteEvent] = []
    for n in dedup:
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
    max_pitch: int = 93,
    min_dur: float = 0.07,
) -> List[RawNoteEvent]:
    """Extract a coherent single-line instrument melody from polyphonic `other` notes.

    Groups simultaneous onsets into time slices (80ms bucket) and runs Viterbi DP
    favoring upper-register skyline notes with smooth melodic continuity.
    """
    cands = [
        n for n in other_notes
        if (n.end - n.start) >= min_dur and min_pitch <= n.pitch <= max_pitch and n.confidence >= 0.30
    ]
    if not cands:
        return []
    cands.sort(key=lambda n: (n.start, -n.pitch))

    # Bucket near-simultaneous onsets into chords/slices (80ms window)
    slices: List[List[RawNoteEvent]] = []
    for n in cands:
        if not slices or (n.start - slices[-1][0].start) > 0.08:
            slices.append([n])
        else:
            # Keep top 4 highest pitches per slice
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
            # Emission: favor skyline (top note), confidence, and sweet-spot melody register (64..84)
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
                    # Smoothness penalty applies across connected melodic phrases (gap < 2.0s)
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

    # Backtrack optimal instrument lead sequence
    chosen: List[RawNoteEvent] = []
    cur = int(np.argmax(dp[-1]))
    for i in range(n_slices - 1, -1, -1):
        chosen.append(slices[i][cur])
        cur = back[i][cur]
    chosen.reverse()

    # Enforce monophonic non-overlapping output
    mono: List[RawNoteEvent] = []
    for n in chosen:
        if mono and n.start < mono[-1].end:
            prev = mono[-1]
            new_end = max(prev.start + 0.05, n.start - 0.005)
            if new_end > prev.start:
                mono[-1] = prev.model_copy(update={"end": round(new_end, 4)})
        mono.append(n)
    return mono


def fuse_dual_melody(
    vocal_raw_notes: List[RawNoteEvent],
    other_raw_notes: List[RawNoteEvent],
    primary_bpm: float,
    vocal_handoff_margin_sec: float = 0.35,
) -> Tuple[List[MelodyNote], List[VocalRest]]:
    """Fuse cleaned vocal notes with instrument lead during non-vocal passages."""
    vocal = _clean_monophonic_vocal(vocal_raw_notes)
    inst = _extract_instrument_lead_viterbi(other_raw_notes)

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

    # Final overlap trim + phrase_id assignment + ornament tagging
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

    # Detect vocal rests (>= 2.0 beats between vocal phrases) for Stage 3 piano fills
    vocal_rests: List[VocalRest] = []
    for i in range(len(vocal_spans) - 1):
        rest_st = vocal_spans[i][1]
        rest_en = vocal_spans[i + 1][0]
        dur_beats = (rest_en - rest_st) / beat_sec
        if dur_beats >= 2.0:
            # Find first vocal note at/after rest_en for target pitch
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
