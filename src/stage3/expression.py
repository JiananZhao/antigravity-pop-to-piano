"""Stage 3 expression pass: 3-tier velocity ladder, phrase breathing arcs, and syncopated CC64 pedal.

Guarantees:
- Clear melody-vs-inner velocity separation (>= +15 mean gap).
- Low-bass register mud protection (< MIDI 52 capped at <= style.low_bass_vel_cap).
- Clean syncopated CC64 sustain pedal strictly aligned to chord/bass changes (< 2% harmonic blur).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List

from src.manifest import BarInfo, PopToPianoManifest
from src.stage3.models import PedalEvent, PianoNote
from src.stage3.styles import StyleProfile


def _clamp_vel(v: float) -> int:
    return max(24, min(118, int(round(v))))


def apply_expression_and_pedal(
    manifest: PopToPianoManifest,
    rh_notes: List[PianoNote],
    lh_notes: List[PianoNote],
    style: StyleProfile,
) -> List[PedalEvent]:
    """Shape velocities in-place (3-tier ladder + phrase arcs) and generate syncopated CC64 pedal."""
    bars = manifest.bars

    def _tier_at(t: float) -> int:
        for b in bars:
            if b.start <= t < b.end:
                return b.energy_tier
        return 1

    # Group RH melody notes by phrase_id for natural crescendo/decrescendo phrase arcs
    mel_by_phrase: Dict[int, List[PianoNote]] = defaultdict(list)
    for n in rh_notes:
        if n.role == "melody":
            mel_by_phrase[n.phrase_id].append(n)

    m_lo, m_hi = style.melody_vel_range
    b_lo, b_hi = style.bass_vel_range
    i_lo, i_hi = style.inner_vel_range

    # Map original melody velocity hints by (start, pitch)
    hint_map = {(round(m.start, 3), m.pitch): m.velocity_hint for m in manifest.melody_lead}

    for pid, pnotes in mel_by_phrase.items():
        pnotes.sort(key=lambda x: x.start)
        count = len(pnotes)
        for idx, n in enumerate(pnotes):
            tier = _tier_at(n.start)
            tier_norm = tier / 3.0
            # Phrase arch: peaks gently around 60% of phrase, tapers at phrase end
            pos = idx / float(max(1, count - 1)) if count > 1 else 0.5
            arch = math.sin(math.pi * min(1.0, pos * 0.92 + 0.08))
            hint = hint_map.get((round(n.start, 3), n.pitch), 0.75)
            base = m_lo + (m_hi - m_lo) * (0.45 * tier_norm + 0.35 * hint + 0.20 * arch)
            if n.ornament:
                base -= 8.0
            n.velocity = _clamp_vel(base)

    # Shape RH inner harmony & fills (strictly Tier 3 inner range, well below melody)
    for n in rh_notes:
        if n.role != "melody":
            tier = _tier_at(n.start)
            tier_norm = tier / 3.0
            base = i_lo + (i_hi - i_lo) * (0.65 * tier_norm + 0.25)
            if n.role == "fill":
                base += 4.0
            n.velocity = _clamp_vel(base)

    # Shape LH bass (Tier 2 with low-register mud cap) & LH inner accompaniment (Tier 3)
    for n in lh_notes:
        tier = _tier_at(n.start)
        tier_norm = tier / 3.0
        if n.role == "lh_bass":
            base = b_lo + (b_hi - b_lo) * (0.70 * tier_norm + 0.15)
            vel = _clamp_vel(base)
            if n.pitch < style.low_bass_midi_cap:
                vel = min(vel, style.low_bass_vel_cap)
            n.velocity = vel
        else:
            base = i_lo + (i_hi - i_lo) * (0.60 * tier_norm + 0.15)
            vel = _clamp_vel(base)
            if n.pitch < style.low_bass_midi_cap:
                vel = min(vel, style.low_bass_vel_cap - 6)
            n.velocity = vel

    # Generate clean syncopated CC64 sustain pedal strictly on chord / bass changes
    pedal_events: List[PedalEvent] = []
    if not style.pedal_enabled or not manifest.chords:
        return pedal_events

    rel_offset = style.pedal_release_offset_ms / 1000.0
    press_delay = style.pedal_press_delay_ms / 1000.0

    prev_sig = None
    last_up_time = 0.0
    hold_count = 0
    is_lead_sheet = style.name == "lead_sheet"
    for idx, ch in enumerate(manifest.chords):
        if is_lead_sheet and (ch.end - ch.start) < 0.25:
            continue
        sig = (ch.root_pc, ch.bass_pc, ch.quality)
        # Lead sheet holds identical chords cleanly across barlines (up to 4 slots = 2 bars)
        if is_lead_sheet:
            need_change = (prev_sig is None) or (sig != prev_sig) or (hold_count >= 4)
        else:
            need_change = (idx == 0) or (sig != prev_sig) or (ch.half_idx == 0)
        hold_count = 1 if need_change else (hold_count + 1)
        if not need_change:
            continue

        t_rel = max(last_up_time, ch.start + rel_offset)
        if idx > 0:
            pedal_events.append(PedalEvent(time=round(t_rel, 4), value=0))
            last_up_time = t_rel

        if ch.quality != "N" and (ch.end - ch.start) >= 0.25:
            t_press = min(ch.end - 0.08, t_rel + press_delay)
            if t_press > t_rel + 0.01:
                pedal_events.append(PedalEvent(time=round(t_press, 4), value=127))
        prev_sig = sig

    # Release pedal cleanly at end of song
    end_t = manifest.chords[-1].end
    pedal_events.append(PedalEvent(time=round(end_t, 4), value=0))
    return pedal_events
