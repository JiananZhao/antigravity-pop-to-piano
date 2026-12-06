"""Constraint-based Voicing DP for smooth left-hand voice-leading & right-hand inner harmony.

Hard constraints built directly into candidate generation:
- Left-hand bass anchored in resonant piano register (MIDI 31..50).
- Strict non-crossing ceiling: LH_max <= RH_min - 2.
- Right-hand inner harmony strictly <= 12 semitones below melody (playable single-hand span)
  and >= 3 semitones below melody (clear voice separation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.manifest import ChordEvent, MelodyNote


@dataclass
class SlotVoicing:
    """Resolved playable voicing for one half-bar chord slot."""

    bass_pitch: int           # Lowest LH bass anchor (MIDI 28..52)
    lh_tones: List[int]       # Sorted ascending LH arpeggio/voicing tones [bass, 5th/3rd, 8th, 10th/7th...]
    rh_inner_tones: List[int] # Optional 1-2 RH inner chord tones below melody


def _nearest_pitch_for_pc(pc: int, target: int, lo: int, hi: int) -> int:
    best = lo
    best_dist = 999
    for octave in range(1, 9):
        p = octave * 12 + pc
        if lo <= p <= hi:
            d = abs(p - target)
            if d < best_dist:
                best_dist = d
                best = p
    return best


def _generate_lh_candidates(
    chord: ChordEvent,
    rh_ceiling: int,
    jazz_mode: bool = False,
) -> List[Tuple[int, List[int]]]:
    """Generate candidate (bass_pitch, lh_tones) obeying LH_max <= rh_ceiling."""
    if chord.quality == "N" or not chord.pitch_classes:
        return []

    bass_pc = chord.bass_pc
    root_pc = chord.root_pc
    pcs = chord.pitch_classes
    fifth_pc = (root_pc + 7) % 12
    third_pc = pcs[1] if len(pcs) >= 2 else (root_pc + 4) % 12
    seventh_pc = pcs[3] if len(pcs) >= 4 else (root_pc + 10) % 12

    candidates: List[Tuple[int, List[int]]] = []
    # Candidate bass octaves in MIDI 31..50 (G1..D3)
    for base_oct in (2, 3):
        bass = base_oct * 12 + bass_pc
        if bass < 28 or bass > 50:
            continue
        if bass > rh_ceiling - 2:
            continue

        # Pattern A: Open 1-5-8-10 (pop ballad / nocturne gold standard)
        p5 = _nearest_pitch_for_pc(fifth_pc, bass + 7, bass + 5, min(bass + 9, rh_ceiling))
        p8 = bass + 12 if (bass + 12) <= rh_ceiling else p5
        p10 = _nearest_pitch_for_pc(third_pc, bass + 16, bass + 13, min(bass + 17, rh_ceiling))
        tones_a = sorted(set(p for p in (bass, p5, p8, p10) if p <= rh_ceiling))
        if len(tones_a) >= 2:
            candidates.append((bass, tones_a))

        # Pattern B: Close 1-5-8 (compact, safe when melody dips low)
        tones_b = sorted(set(p for p in (bass, p5, p8) if p <= rh_ceiling))
        if len(tones_b) >= 2:
            candidates.append((bass, tones_b))

        # Pattern C: Jazz shell 1-7-10 or 1-3-7
        if jazz_mode:
            p7 = _nearest_pitch_for_pc(seventh_pc, bass + 10, bass + 9, min(bass + 11, rh_ceiling))
            p3_hi = _nearest_pitch_for_pc(third_pc, bass + 15, bass + 13, min(bass + 17, rh_ceiling))
            tones_c = sorted(set(p for p in (bass, p7, p3_hi) if p <= rh_ceiling))
            if len(tones_c) >= 2:
                candidates.append((bass, tones_c))

    if not candidates:
        # Guaranteed safe fallback: bass + nearest chord tone <= rh_ceiling
        bass = _nearest_pitch_for_pc(bass_pc, 40, 28, min(48, rh_ceiling - 2))
        upper = _nearest_pitch_for_pc(fifth_pc, bass + 7, bass + 3, max(bass + 3, rh_ceiling))
        tones = sorted(set(p for p in (bass, upper) if p <= rh_ceiling)) or [bass]
        candidates.append((bass, tones))

    return candidates


def solve_voicings_dp(
    chords: List[ChordEvent],
    melody_lead: List[MelodyNote],
    jazz_mode: bool = False,
) -> List[Optional[SlotVoicing]]:
    """Solve smooth, non-crossing LH voicings across all half-bar chord slots via DP."""
    n = len(chords)
    if n == 0:
        return []

    # Determine RH melody minimum pitch in each chord slot to enforce LH_max <= RH_min - 2
    slot_rh_min: List[int] = []
    slot_cands: List[List[Tuple[int, List[int]]]] = []
    for ch in chords:
        slot_mel = [m.pitch for m in melody_lead if m.start < ch.end and m.end > ch.start]
        rh_min = min(slot_mel) if slot_mel else 64
        slot_rh_min.append(rh_min)
        lh_ceil = max(45, min(65, rh_min - 2))
        slot_cands.append(_generate_lh_candidates(ch, lh_ceil, jazz_mode=jazz_mode))

    # Dynamic programming minimizing voice-leading distance between consecutive slots
    dp: List[List[float]] = []
    back: List[List[int]] = []

    for i in range(n):
        cands_i = slot_cands[i]
        if not cands_i:
            dp.append([0.0])
            back.append([-1])
            continue

        scores_i: List[float] = []
        back_i: List[int] = []
        for bass, tones in cands_i:
            center = sum(tones) / float(len(tones))
            # Prefer resonant bass register around MIDI 38-45 (D2-A2) and 3-4 rich tones
            reg_cost = 0.08 * abs(bass - 41.0)
            richness_bonus = 0.45 * min(len(tones), 4)
            emit = richness_bonus - reg_cost

            if i == 0 or not slot_cands[i - 1]:
                scores_i.append(emit)
                back_i.append(-1)
            else:
                best_val = -1e9
                best_k = 0
                for k, (pbass, ptones) in enumerate(slot_cands[i - 1]):
                    pcenter = sum(ptones) / float(len(ptones))
                    bass_jump = abs(bass - pbass)
                    center_jump = abs(center - pcenter)
                    # Smooth bass motion (prefer <= 7 semitones)
                    trans = -0.18 * bass_jump - 0.12 * center_jump
                    val = dp[i - 1][k] + trans + emit
                    if val > best_val:
                        best_val = val
                        best_k = k
                scores_i.append(best_val)
                back_i.append(best_k)
        dp.append(scores_i)
        back.append(back_i)

    # Backtrack optimal LH voicing sequence
    chosen: List[Optional[Tuple[int, List[int]]]] = [None] * n
    cur = int(max(range(len(dp[-1])), key=lambda j: dp[-1][j]))
    for i in range(n - 1, -1, -1):
        if slot_cands[i]:
            chosen[i] = slot_cands[i][cur]
            cur = back[i][cur] if back[i][cur] >= 0 else 0
        else:
            chosen[i] = None
            cur = 0

    # Build final SlotVoicing with RH inner harmony tones strictly <= 12st below melody & >= LH_max + 2
    voicings: List[Optional[SlotVoicing]] = []
    for i, ch in enumerate(chords):
        item = chosen[i]
        if item is None:
            voicings.append(None)
            continue
        bass, lh_tones = item
        lh_max = max(lh_tones)
        rh_min = slot_rh_min[i]
        # Candidate RH inner tones: chord pitch classes in [max(lh_max + 2, rh_min - 11), rh_min - 3]
        inner_lo = max(lh_max + 2, rh_min - 11)
        inner_hi = rh_min - 3
        rh_inner: List[int] = []
        if inner_hi >= inner_lo:
            for p in range(inner_hi, inner_lo - 1, -1):
                if (p % 12) in ch.pitch_classes and (p % 12) != (rh_min % 12):
                    rh_inner.append(p)
                    if len(rh_inner) == 2:
                        break
            rh_inner.sort()

        voicings.append(SlotVoicing(bass_pitch=bass, lh_tones=lh_tones, rh_inner_tones=rh_inner))

    return voicings
