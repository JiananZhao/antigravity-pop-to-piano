"""Unified symbolic music Intermediate Representation (IR) — Schema v1.2.

This module defines the Pydantic v2 contract (`PopToPianoManifest`) between
Stage 2 (CPU musical understanding) and Stage 3 (constraint-based multi-style
arrangement), enabling `--style-only` re-arrangement in seconds without
re-running GPU source separation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "1.2"

NOTE_NAME_TO_PC: Dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

WeightLicenseTier = Literal[
    "permissive",
    "mit_with_training_data_notice",
    "cc_by_nc_sa_4_0",
    "research_only",
    "unknown",
]

EffectiveOutputLicenseTier = Literal[
    "permissive",
    "research_and_personal_only",
]


class BackendProvenance(BaseModel):
    name: str = Field(..., min_length=1)
    version: Optional[str] = None
    weight_license: WeightLicenseTier
    notes: Optional[str] = None


class Provenance(BaseModel):
    code_license: str = Field(default="MIT")
    effective_output_license_tier: EffectiveOutputLicenseTier = Field(
        default="research_and_personal_only"
    )
    backends: Dict[str, BackendProvenance] = Field(default_factory=dict)

    @model_validator(mode="after")
    def verify_effective_tier(self) -> "Provenance":
        restricted = {"research_only", "cc_by_nc_sa_4_0", "mit_with_training_data_notice", "unknown"}
        has_restricted = any(b.weight_license in restricted for b in self.backends.values())
        if has_restricted and self.effective_output_license_tier == "permissive":
            raise ValueError(
                "effective_output_license_tier cannot be 'permissive' when any backend uses "
                "restricted/research/non-commercial weights."
            )
        return self


class AudioMeta(BaseModel):
    source_id: str = Field(..., min_length=1, description="Anonymized track ID (no personal paths)")
    duration_sec: float = Field(..., gt=0.0)
    sample_rate: int = Field(default=44100, gt=0)


class TimeSignatureSegment(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    numerator: int = Field(default=4, ge=1, le=12)
    denominator: int = Field(default=4, ge=1, le=16)

    @model_validator(mode="after")
    def check_times(self) -> "TimeSignatureSegment":
        if self.end <= self.start:
            raise ValueError("TimeSignatureSegment end must be > start")
        return self


class TempoMap(BaseModel):
    primary_bpm: float = Field(..., gt=20.0, lt=300.0)
    beats_sec: List[float] = Field(default_factory=list)
    downbeats_sec: List[float] = Field(default_factory=list)
    time_signatures: List[TimeSignatureSegment] = Field(default_factory=list)


class KeySegment(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    key_root: str = Field(..., description="Pitch class name, e.g. 'G', 'Ab', 'F#'")
    key_root_pc: int = Field(..., ge=0, le=11)
    key_mode: Literal["major", "minor"]
    confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_key_consistency(self) -> "KeySegment":
        if self.end <= self.start:
            raise ValueError("KeySegment end must be > start")
        if self.key_root not in NOTE_NAME_TO_PC:
            raise ValueError(f"Unsupported key_root: {self.key_root}")
        if NOTE_NAME_TO_PC[self.key_root] != self.key_root_pc:
            raise ValueError(
                f"key_root '{self.key_root}' (pc={NOTE_NAME_TO_PC[self.key_root]}) "
                f"does not match key_root_pc={self.key_root_pc}"
            )
        return self


class BarInfo(BaseModel):
    bar_idx: int = Field(..., ge=0)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    energy_tier: int = Field(..., ge=0, le=3)
    vocal_active_ratio: float = Field(..., ge=0.0, le=1.0)
    other_active_ratio: float = Field(..., ge=0.0, le=1.0)
    drum_groove: Literal["sparse", "steady", "driving", "syncopated"]

    @model_validator(mode="after")
    def check_times(self) -> "BarInfo":
        if self.end <= self.start:
            raise ValueError("BarInfo end must be > start")
        return self


ChordQuality = Literal[
    "maj", "min", "maj7", "min7", "dom7", "sus4", "dim", "aug", "add9", "N"
]


class ChordEvent(BaseModel):
    bar_idx: int = Field(..., ge=0)
    half_idx: int = Field(..., ge=0, le=1)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    symbol: str = Field(..., min_length=1)
    root_pc: int = Field(..., ge=0, le=11)
    bass_pc: int = Field(..., ge=0, le=11)
    quality: ChordQuality
    pitch_classes: List[int] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_chord(self) -> "ChordEvent":
        if self.end <= self.start:
            raise ValueError("ChordEvent end must be > start")
        if any(pc < 0 or pc > 11 for pc in self.pitch_classes):
            raise ValueError("pitch_classes values must be in 0..11")
        return self


class BassNote(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    pitch: int = Field(..., ge=21, le=72)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_times(self) -> "BassNote":
        if self.end <= self.start:
            raise ValueError("BassNote end must be > start")
        return self


class MelodyNote(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    pitch: int = Field(..., ge=21, le=108)
    velocity_hint: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    source: Literal["vocal", "instrument_lead"]
    phrase_id: int = Field(..., ge=0)
    ornament: bool = Field(default=False, description="True for intentional grace notes / runs")

    @model_validator(mode="after")
    def check_times(self) -> "MelodyNote":
        if self.end <= self.start:
            raise ValueError("MelodyNote end must be > start")
        return self


class VocalRest(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    duration_beats: float = Field(..., gt=0.0)
    next_target_pitch: Optional[int] = Field(default=None, ge=21, le=108)

    @model_validator(mode="after")
    def check_times(self) -> "VocalRest":
        if self.end <= self.start:
            raise ValueError("VocalRest end must be > start")
        return self


class PopToPianoManifest(BaseModel):
    schema_version: str = Field(default=SCHEMA_VERSION)
    provenance: Provenance
    audio: AudioMeta
    tempo_map: TempoMap
    key_segments: List[KeySegment] = Field(..., min_length=1)
    bars: List[BarInfo] = Field(default_factory=list)
    chords: List[ChordEvent] = Field(default_factory=list)
    bass_notes: List[BassNote] = Field(default_factory=list)
    melody_lead: List[MelodyNote] = Field(default_factory=list)
    vocal_rests: List[VocalRest] = Field(default_factory=list)


def export_json_schema(out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = PopToPianoManifest.model_json_schema()
    path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_manifest(manifest: PopToPianoManifest, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_manifest(in_path: str | Path) -> PopToPianoManifest:
    path = Path(in_path)
    return PopToPianoManifest.model_validate_json(path.read_text(encoding="utf-8"))
