"""Type-1 dual-track MIDI writer (Tempo track + Right Hand + Left Hand with CC64 pedal)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import mido

from src.stage3.models import ArrangementPlan, PedalEvent, PianoNote

TICKS_PER_BEAT = 480


def _sec_to_tick(sec: float, bpm: float, tpb: int = TICKS_PER_BEAT) -> int:
    return max(0, int(round(sec * (bpm / 60.0) * tpb)))


def _build_note_track(
    name: str,
    notes: List[PianoNote],
    bpm: float,
    channel: int = 0,
    pedal_events: List[PedalEvent] | None = None,
) -> mido.MidiTrack:
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    # Acoustic Grand Piano (GM Program 0)
    track.append(mido.Message("program_change", program=0, channel=channel, time=0))

    # Event tuple: (tick, sort_priority, mido.Message)
    # Priority order at identical tick: pedal_off (0) < note_off (1) < note_on (2) < pedal_on (3)
    raw_events: List[Tuple[int, int, mido.Message]] = []

    for n in notes:
        t_on = _sec_to_tick(n.start, bpm)
        t_off = max(t_on + 1, _sec_to_tick(n.end, bpm))
        vel = max(1, min(127, int(n.velocity)))
        raw_events.append((t_on, 2, mido.Message("note_on", note=n.pitch, velocity=vel, channel=channel, time=0)))
        raw_events.append((t_off, 1, mido.Message("note_off", note=n.pitch, velocity=0, channel=channel, time=0)))

    if pedal_events:
        for pe in pedal_events:
            tick = _sec_to_tick(pe.time, bpm)
            prio = 0 if pe.value == 0 else 3
            raw_events.append(
                (tick, prio, mido.Message("control_change", control=64, value=int(pe.value), channel=channel, time=0))
            )

    raw_events.sort(key=lambda item: (item[0], item[1]))
    cur_tick = 0
    for tick, _prio, msg in raw_events:
        delta = max(0, tick - cur_tick)
        track.append(msg.copy(time=delta))
        cur_tick = tick

    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def write_arrangement_midi(plan: ArrangementPlan, out_path: str | Path) -> Path:
    """Write ArrangementPlan to a clean Type-1 dual-track MIDI file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)

    # Track 0: Global tempo & time signature
    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("track_name", name=f"Piano Arrangement ({plan.style_name})", time=0))
    meta_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(plan.primary_bpm), time=0))
    meta_track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=plan.time_sig_num,
            denominator=plan.time_sig_den,
            clocks_per_click=24,
            notated_32nd_notes_per_beat=8,
            time=0,
        )
    )
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    # Track 1: Right Hand (channel 0)
    mid.tracks.append(_build_note_track("Right Hand", plan.rh_notes, plan.primary_bpm, channel=0))

    # Track 2: Left Hand + CC64 Sustain Pedal (channel 0 so single-piano SFZ pedals both hands cleanly)
    mid.tracks.append(
        _build_note_track(
            "Left Hand",
            plan.lh_notes,
            plan.primary_bpm,
            channel=0,
            pedal_events=plan.pedal_events,
        )
    )

    mid.save(str(path))
    return path
