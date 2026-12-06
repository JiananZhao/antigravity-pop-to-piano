"""Stage 3 texture generator: multi-tier LH patterns, RH melody/inner harmony, and vocal-rest fills."""

from __future__ import annotations

from typing import Dict, List, Optional

from src.manifest import BarInfo, ChordEvent, MelodyNote, PopToPianoManifest, VocalRest
from src.stage3.models import PianoNote
from src.stage3.styles import StyleProfile
from src.stage3.voicing_dp import SlotVoicing


def _bar_map(bars: List[BarInfo]) -> Dict[int, BarInfo]:
    return {b.bar_idx: b for b in bars}


def _apply_swing(offset_beats: float, swing_ratio: float) -> float:
    """Delay off-beat 8th notes slightly when swing_ratio > 0."""
    if swing_ratio <= 0.0:
        return offset_beats
    frac = offset_beats - int(offset_beats)
    if abs(frac - 0.5) < 0.08:
        return offset_beats + swing_ratio
    return offset_beats


def _emit_lh_slot_texture(
    chord: ChordEvent,
    voicing: SlotVoicing,
    texture: str,
    beat_sec: float,
    swing_ratio: float,
) -> List[PianoNote]:
    """Generate LH accompaniment notes for a single half-bar chord slot."""
    st = chord.start
    en = chord.end
    dur = en - st
    if dur < 0.15:
        return []

    tones = voicing.lh_tones
    bass = voicing.bass_pitch
    notes: List[PianoNote] = []

    def _add(t0: float, t1: float, pitch: int, role: str) -> None:
        t0_c = max(st, t0)
        t1_c = min(en, t1)
        if t1_c - t0_c >= 0.08:
            notes.append(
                PianoNote(
                    start=round(t0_c, 4),
                    end=round(t1_c, 4),
                    pitch=int(pitch),
                    velocity=60,  # shaped in expression.py
                    hand="LH",
                    role=role,  # type: ignore[arg-type]
                )
            )

    if texture == "sparse_open":
        # Sustained bass + gentle fifth/octave on beat 2 of the slot
        _add(st, en - 0.02, bass, "lh_bass")
        if len(tones) >= 2 and dur >= 0.6 * beat_sec:
            _add(st + 0.5 * dur, en - 0.02, tones[1], "lh_inner")
        return notes

    if texture == "jazz_shell":
        # Bass on downbeat + syncopated shell chord tones (arpeggiated slightly if > 12st)
        _add(st, st + 0.75 * dur, bass, "lh_bass")
        shell = [p for p in tones[1:] if p - tones[1] <= 10][:2]
        comp_t = st + _apply_swing(0.5, swing_ratio) * min(beat_sec, dur * 0.6)
        for p in shell:
            _add(comp_t, en - 0.03, p, "lh_inner")
        return notes

    # Build 8th-note grid inside the half-bar slot (typically 4 eighth notes in 4/4)
    n_eighths = max(2, min(4, int(round(dur / (0.5 * beat_sec)))))
    step = dur / float(n_eighths)

    if texture == "broken_8th":
        # Bass -> 5th -> 8th -> 5th (flowing ballad pattern)
        seq_idx = [0, 1, 2, 1]
        for k in range(n_eighths):
            p = tones[min(seq_idx[k % len(seq_idx)], len(tones) - 1)]
            t0 = st + _apply_swing(k * 0.5, swing_ratio) * (step * 2.0)
            # Sustain bass note across the half-bar for warm foundation
            t1 = (en - 0.02) if k == 0 else min(en - 0.02, t0 + step * 1.45)
            _add(t0, t1, p, "lh_bass" if k == 0 else "lh_inner")
        return notes

    if texture == "flowing_arpeggio":
        # Ascending 1 -> 5 -> 8 -> 10 (or wrap smoothly)
        seq_idx = [0, 1, 2, 3]
        for k in range(n_eighths):
            p = tones[min(seq_idx[k % len(seq_idx)], len(tones) - 1)]
            t0 = st + k * step
            t1 = (en - 0.02) if k == 0 else min(en - 0.02, t0 + step * 1.65)
            _add(t0, t1, p, "lh_bass" if k == 0 else "lh_inner")
        return notes

    if texture == "driving_8th":
        # Rhythmic pop pulse: bass on 1, upper dyad/broken on 2-3-4
        _add(st, st + step * 1.8, bass, "lh_bass")
        mid_tone = tones[min(1, len(tones) - 1)]
        hi_tone = tones[min(2, len(tones) - 1)]
        for k in range(1, n_eighths):
            t0 = st + k * step
            t1 = min(en - 0.02, t0 + step * 0.92)
            _add(t0, t1, mid_tone if k % 2 == 1 else hi_tone, "lh_inner")
        return notes

    # climax_sweep: rich bass + sweeping arpeggio up to 10th
    _add(st, en - 0.02, bass, "lh_bass")
    sweep_tones = tones[1:] if len(tones) > 1 else tones
    for k in range(1, n_eighths):
        p = sweep_tones[(k - 1) % len(sweep_tones)]
        t0 = st + k * step
        t1 = min(en - 0.02, t0 + step * 1.8)
        _add(t0, t1, p, "lh_inner")
    return notes


def generate_arrangement_notes(
    manifest: PopToPianoManifest,
    voicings: List[Optional[SlotVoicing]],
    style: StyleProfile,
) -> tuple[List[PianoNote], List[PianoNote]]:
    """Generate raw RH and LH PianoNote lists before expression & playability passes."""
    bars_by_idx = _bar_map(manifest.bars)
    beat_sec = 60.0 / max(manifest.tempo_map.primary_bpm, 30.0)

    rh_notes: List[PianoNote] = []
    lh_notes: List[PianoNote] = []

    # 1. Right Hand primary melody (vocal + instrument_lead)
    for m in manifest.melody_lead:
        bar = next((b for b in manifest.bars if b.start <= m.start < b.end), None)
        tier = bar.energy_tier if bar else 1
        rh_notes.append(
            PianoNote(
                start=m.start,
                end=m.end,
                pitch=m.pitch,
                velocity=85,  # shaped in expression.py using velocity_hint & tier
                hand="RH",
                role="melody",
                phrase_id=m.phrase_id,
                ornament=m.ornament,
            )
        )
        # Optional climax octave doubling for virtuoso styles on strong, longer notes
        if (
            style.climax_octave_melody
            and tier >= 3
            and not m.ornament
            and (m.end - m.start) >= 0.30
            and m.pitch >= 67
        ):
            rh_notes.append(
                PianoNote(
                    start=m.start,
                    end=m.end,
                    pitch=m.pitch - 12,
                    velocity=70,
                    hand="RH",
                    role="rh_harmony",
                    phrase_id=m.phrase_id,
                )
            )

    # 2. Left Hand textures + Right Hand inner chord tones on strong half-bar beats
    for chord, voicing in zip(manifest.chords, voicings):
        if voicing is None:
            continue
        bar = bars_by_idx.get(chord.bar_idx)
        tier = bar.energy_tier if bar else 1
        texture = style.textures_by_tier.get(tier, "broken_8th")

        lh_notes.extend(
            _emit_lh_slot_texture(
                chord=chord,
                voicing=voicing,
                texture=texture,
                beat_sec=beat_sec,
                swing_ratio=style.swing_ratio,
            )
        )

        # Add gentle RH inner harmony on downbeat of chord slot in mid/high energy sections
        if tier >= style.rh_inner_harmony_min_tier and voicing.rh_inner_tones:
            # Find melody note near chord onset to synchronize attack cleanly
            slot_mel = [
                m for m in manifest.melody_lead
                if abs(m.start - chord.start) <= 0.25 and not m.ornament
            ]
            if slot_mel:
                anchor = slot_mel[0]
                harm_end = min(chord.end - 0.03, max(anchor.end, chord.start + 0.5 * (chord.end - chord.start)))
                if harm_end - anchor.start >= 0.12:
                    # Emit 1 inner tone on tier 1-2, up to 2 on tier 3
                    n_inner = 2 if tier >= 3 else 1
                    for hp in voicing.rh_inner_tones[-n_inner:]:
                        if anchor.pitch - hp <= 12 and anchor.pitch - hp >= 3:
                            rh_notes.append(
                                PianoNote(
                                    start=anchor.start,
                                    end=round(harm_end, 4),
                                    pitch=hp,
                                    velocity=55,
                                    hand="RH",
                                    role="rh_harmony",
                                    phrase_id=anchor.phrase_id,
                                )
                            )

    # 3. Tasteful vocal-rest arpeggio fills (only when no melody_lead is already playing in the rest)
    if style.fill_enabled and manifest.vocal_rests:
        for rest in manifest.vocal_rests:
            if rest.duration_beats < 2.2:
                continue
            has_existing = any(
                m.start < rest.end - 0.15 and m.end > rest.start + 0.15
                for m in manifest.melody_lead
            )
            if has_existing:
                continue
            # Find chord covering the rest
            ch = next((c for c in manifest.chords if c.start <= rest.start + 0.2 < c.end), None)
            if ch is None or not ch.pitch_classes:
                continue
            target = rest.next_target_pitch or 69
            # Build a 3-note ascending chord-tone lead-in occupying the last 1.5 beats of the rest
            fill_dur = min(1.5 * beat_sec, (rest.end - rest.start) * 0.65)
            fill_start = rest.end - fill_dur - 0.05
            if fill_start <= rest.start + 0.1:
                continue
            cands = [p for p in range(max(55, target - 12), min(84, target - 1)) if (p % 12) in ch.pitch_classes]
            if len(cands) < 2:
                continue
            chosen_fill = cands[-3:]
            step = fill_dur / float(len(chosen_fill))
            for k, fp in enumerate(chosen_fill):
                t0 = fill_start + k * step
                t1 = min(rest.end - 0.03, t0 + step * 1.15)
                if t1 - t0 >= 0.09:
                    rh_notes.append(
                        PianoNote(
                            start=round(t0, 4),
                            end=round(t1, 4),
                            pitch=fp,
                            velocity=58,
                            hand="RH",
                            role="fill",
                        )
                    )

    return rh_notes, lh_notes
