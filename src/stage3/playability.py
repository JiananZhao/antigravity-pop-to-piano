"""Stage 3 final physical playability validator & deterministic guardrail.

Enforces hard KPI invariants on the assembled RH and LH note lists:
- Zero simultaneous hand spans > 16 semitones (and <= 12 soft limit for inner harmony).
- Zero same-pitch overlaps within a hand or across hands.
- Strict non-crossing at simultaneous onsets: LH_max <= RH_min - 2.
- Zero non-ornament micro-staccato glitches (< 80 ms).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from src.stage3.models import PianoNote


def _enforce_single_hand_rules(
    notes: List[PianoNote],
    max_simul_span: int = 12,
    min_non_ornament_dur: float = 0.085,
) -> List[PianoNote]:
    """Clean a single hand's notes: min duration, same-pitch dedup, and span <= max_simul_span."""
    cleaned: List[PianoNote] = []
    for n in notes:
        pitch = max(21, min(108, int(n.pitch)))
        st = max(0.0, float(n.start))
        en = float(n.end)
        if not n.ornament and (en - st) < min_non_ornament_dur:
            en = st + min_non_ornament_dur
        if en <= st + 0.02:
            continue
        cleaned.append(
            PianoNote(
                start=round(st, 4),
                end=round(en, 4),
                pitch=pitch,
                velocity=n.velocity,
                hand=n.hand,
                role=n.role,
                phrase_id=n.phrase_id,
                ornament=n.ornament,
                roll=n.roll,
            )
        )

    # Sort by onset, prioritizing melody > lh_bass > fill > inner harmony
    role_prio = {"melody": 0, "lh_bass": 1, "fill": 2, "rh_harmony": 3, "lh_inner": 4}
    cleaned.sort(key=lambda x: (x.start, role_prio.get(x.role, 5), -x.pitch))

    # 1. Prevent same-pitch overlap within the same hand
    by_pitch: Dict[int, List[PianoNote]] = {}
    for n in cleaned:
        lst = by_pitch.setdefault(n.pitch, [])
        if lst and n.start < lst[-1].end:
            prev = lst[-1]
            if abs(n.start - prev.start) < 0.03:
                # Duplicate simultaneous pitch: keep higher priority note
                continue
            new_end = max(prev.start + 0.05, n.start - 0.01)
            if new_end > prev.start + 0.04:
                prev.end = round(new_end, 4)
        lst.append(n)

    flat = [n for lst in by_pitch.values() for n in lst]
    flat.sort(key=lambda x: (x.start, role_prio.get(x.role, 5), -x.pitch))

    # 2. Enforce simultaneous onset span <= max_simul_span (35ms cluster window)
    kept: List[PianoNote] = []
    i = 0
    while i < len(flat):
        cluster = [flat[i]]
        j = i + 1
        while j < len(flat) and (flat[j].start - flat[i].start) <= 0.035:
            cluster.append(flat[j])
            j += 1

        if len(cluster) == 1:
            kept.append(cluster[0])
        else:
            # Anchor on highest-priority note (melody in RH, bass in LH)
            cluster.sort(key=lambda x: (role_prio.get(x.role, 5), -x.pitch))
            anchor = cluster[0]
            accepted = [anchor]
            for cand in cluster[1:]:
                pitches = [x.pitch for x in accepted] + [cand.pitch]
                if max(pitches) - min(pitches) <= max_simul_span:
                    accepted.append(cand)
            kept.extend(accepted)
        i = j

    kept.sort(key=lambda x: (x.start, x.pitch))
    return kept


def enforce_playability(
    rh_notes: List[PianoNote],
    lh_notes: List[PianoNote],
    max_rh_span: int = 12,
    max_lh_span: int = 12,
) -> Tuple[List[PianoNote], List[PianoNote]]:
    """Enforce single-hand spans, non-overlap, and strict cross-hand non-crossing (LH_max <= RH_min - 2)."""
    rh = _enforce_single_hand_rules(rh_notes, max_simul_span=max_rh_span)
    lh = _enforce_single_hand_rules(lh_notes, max_simul_span=max_lh_span)

    # Cross-hand non-crossing check: if an LH note collides with active RH melody/note, drop or lower LH inner
    final_lh: List[PianoNote] = []
    for ln in lh:
        overlapping_rh = [rn.pitch for rn in rh if rn.start < ln.end and rn.end > ln.start]
        if overlapping_rh:
            rh_min = min(overlapping_rh)
            if ln.pitch > rh_min - 2:
                # Try dropping one octave if still in playable bass range and not colliding with another LH pitch
                shifted = ln.pitch - 12
                if shifted >= 28 and shifted <= rh_min - 2:
                    ln = PianoNote(
                        start=ln.start,
                        end=ln.end,
                        pitch=shifted,
                        velocity=ln.velocity,
                        hand="LH",
                        role=ln.role,
                        phrase_id=ln.phrase_id,
                        ornament=ln.ornament,
                        roll=ln.roll,
                    )
                    final_lh.append(ln)
                # Otherwise drop colliding inner note cleanly (never touch RH melody)
                continue
        final_lh.append(ln)

    # Re-run same-pitch dedup on LH in case octave shift created a duplicate
    final_lh = _enforce_single_hand_rules(final_lh, max_simul_span=max_lh_span)
    return rh, final_lh


def compute_playability_telemetry(
    rh_notes: List[PianoNote],
    lh_notes: List[PianoNote],
) -> Dict[str, object]:
    """Compute hard KPI telemetry directly from arranged RH and LH note lists."""
    def _hand_spans(notes: List[PianoNote]) -> List[int]:
        if not notes:
            return [0]
        ordered = sorted(notes, key=lambda x: x.start)
        spans: List[int] = []
        i = 0
        while i < len(ordered):
            cluster = [ordered[i].pitch]
            j = i + 1
            while j < len(ordered) and (ordered[j].start - ordered[i].start) <= 0.035:
                cluster.append(ordered[j].pitch)
                j += 1
            spans.append(max(cluster) - min(cluster))
            i = j
        return spans

    rh_spans = _hand_spans(rh_notes)
    lh_spans = _hand_spans(lh_notes)
    all_notes = rh_notes + lh_notes
    non_orn = [n for n in all_notes if not n.ornament]
    short_non_orn = sum(1 for n in non_orn if (n.end - n.start) < 0.080)

    mel_vels = [n.velocity for n in rh_notes if n.role == "melody"]
    inner_vels = [n.velocity for n in all_notes if n.role in ("rh_harmony", "lh_inner")]
    mel_mean = sum(mel_vels) / len(mel_vels) if mel_vels else 0.0
    inner_mean = sum(inner_vels) / len(inner_vels) if inner_vels else 0.0

    crossings = 0
    for ln in lh_notes:
        if any(rn.start < ln.end and rn.end > ln.start and ln.pitch > rn.pitch - 2 for rn in rh_notes):
            crossings += 1

    return {
        "total_notes": len(all_notes),
        "rh_notes": len(rh_notes),
        "lh_notes": len(lh_notes),
        "rh_max_span_st": max(rh_spans),
        "lh_max_span_st": max(lh_spans),
        "spans_over_16st": sum(1 for s in (rh_spans + lh_spans) if s > 16),
        "short_non_ornament_ratio": round(short_non_orn / max(1, len(non_orn)), 4),
        "melody_mean_vel": round(mel_mean, 2),
        "inner_mean_vel": round(inner_mean, 2),
        "velocity_separation_gap": round(mel_mean - inner_mean, 2),
        "hand_crossings": crossings,
    }
