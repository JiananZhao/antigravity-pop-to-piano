"""Internal symbolic note and pedal representations for Stage 3 arrangement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal

Hand = Literal["RH", "LH"]
VoiceRole = Literal["melody", "rh_harmony", "lh_bass", "lh_inner", "fill"]


@dataclass
class PianoNote:
    start: float
    end: float
    pitch: int
    velocity: int
    hand: Hand
    role: VoiceRole
    phrase_id: int = 0
    ornament: bool = False
    roll: bool = False


@dataclass
class PedalEvent:
    time: float
    value: int  # 0 (up) or 127 (down)


@dataclass
class ArrangementPlan:
    style_name: str
    primary_bpm: float
    time_sig_num: int
    time_sig_den: int
    rh_notes: List[PianoNote] = field(default_factory=list)
    lh_notes: List[PianoNote] = field(default_factory=list)
    pedal_events: List[PedalEvent] = field(default_factory=list)
