"""Stage 1 derived features cache contract (`features_cache.npz` + `features_meta.json`).

Decouples GPU perception (Stage 1) from pure-CPU musical understanding (Stage 2)
without storing copyrighted audio files in local/CI fixtures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, model_validator

from src.manifest import Provenance

FEATURES_SCHEMA_VERSION = "1.2"


class RawNoteEvent(BaseModel):
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    pitch: int = Field(..., ge=21, le=108)
    confidence: float = Field(..., ge=0.0, le=1.0)
    velocity: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_times(self) -> "RawNoteEvent":
        if self.end <= self.start:
            raise ValueError("RawNoteEvent end must be > start")
        return self


class FeaturesMeta(BaseModel):
    schema_version: str = Field(default=FEATURES_SCHEMA_VERSION)
    source_id: str = Field(..., min_length=1)
    audio_duration_sec: float = Field(..., gt=0.0)
    feature_sr: int = Field(default=22050, gt=0)
    hop_length: int = Field(default=256, gt=0)
    stem_names: List[str] = Field(default_factory=lambda: ["vocals", "bass", "drums", "other"])
    btc_chord_vocab: List[str] = Field(default_factory=list)
    some_raw_notes: List[RawNoteEvent] = Field(default_factory=list)
    basic_pitch_other_notes: List[RawNoteEvent] = Field(default_factory=list)
    independent_ref_f0_tracker: Optional[str] = Field(
        default=None,
        description="Name of independent F0 tracker (distinct from SOME) used for pitch-accuracy auditing",
    )
    provenance: Provenance


@dataclass
class FeaturesCacheBundle:
    """In-memory bundle pairing validated metadata with compressed NumPy arrays."""

    meta: FeaturesMeta
    frame_times: np.ndarray          # float32[T]
    cqt_bass: np.ndarray             # float32[36, T] (C1..C4)
    chroma_other: np.ndarray         # float32[12, T]
    drums_onset_kick: np.ndarray     # float32[T]
    drums_onset_snare: np.ndarray    # float32[T]
    stem_rms: np.ndarray             # float32[4, T]
    btc_chord_probs: np.ndarray      # float32[T_c, C] (full probability distribution for 3-way voting)
    beat_activations: np.ndarray     # float32[T_b, 2] (beat, downbeat)
    independent_ref_f0: Optional[np.ndarray] = None  # float32[T] Hz (0 or NaN when unvoiced)

    def validate_arrays(self) -> None:
        if self.frame_times.ndim != 1 or len(self.frame_times) == 0:
            raise ValueError("frame_times must be a non-empty 1D array")
        T = len(self.frame_times)
        if self.cqt_bass.shape != (36, T):
            raise ValueError(f"cqt_bass shape {self.cqt_bass.shape} != (36, {T})")
        if self.chroma_other.shape != (12, T):
            raise ValueError(f"chroma_other shape {self.chroma_other.shape} != (12, {T})")
        if self.drums_onset_kick.shape != (T,):
            raise ValueError(f"drums_onset_kick shape {self.drums_onset_kick.shape} != ({T},)")
        if self.drums_onset_snare.shape != (T,):
            raise ValueError(f"drums_onset_snare shape {self.drums_onset_snare.shape} != ({T},)")
        if self.stem_rms.shape != (4, T):
            raise ValueError(f"stem_rms shape {self.stem_rms.shape} != (4, {T})")
        if self.btc_chord_probs.ndim != 2:
            raise ValueError("btc_chord_probs must be 2D [T_c, C]")
        if self.meta.btc_chord_vocab and self.btc_chord_probs.shape[1] != len(self.meta.btc_chord_vocab):
            raise ValueError(
                f"btc_chord_probs vocab dim {self.btc_chord_probs.shape[1]} != "
                f"len(btc_chord_vocab) {len(self.meta.btc_chord_vocab)}"
            )
        if self.beat_activations.ndim != 2 or self.beat_activations.shape[1] != 2:
            raise ValueError("beat_activations must have shape [T_b, 2]")
        if self.independent_ref_f0 is not None and self.independent_ref_f0.shape != (T,):
            raise ValueError(f"independent_ref_f0 shape {self.independent_ref_f0.shape} != ({T},)")


def save_features_cache(bundle: FeaturesCacheBundle, out_dir: str | Path) -> Tuple[Path, Path]:
    bundle.validate_arrays()
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "features_meta.json"
    npz_path = d / "features_cache.npz"

    meta_path.write_text(bundle.meta.model_dump_json(indent=2), encoding="utf-8")
    arrays: Dict[str, np.ndarray] = {
        "frame_times": bundle.frame_times.astype(np.float32),
        "cqt_bass": bundle.cqt_bass.astype(np.float32),
        "chroma_other": bundle.chroma_other.astype(np.float32),
        "drums_onset_kick": bundle.drums_onset_kick.astype(np.float32),
        "drums_onset_snare": bundle.drums_onset_snare.astype(np.float32),
        "stem_rms": bundle.stem_rms.astype(np.float32),
        "btc_chord_probs": bundle.btc_chord_probs.astype(np.float32),
        "beat_activations": bundle.beat_activations.astype(np.float32),
    }
    if bundle.independent_ref_f0 is not None:
        arrays["independent_ref_f0"] = bundle.independent_ref_f0.astype(np.float32)
    np.savez_compressed(npz_path, **arrays)
    return npz_path, meta_path


def load_features_cache(in_dir: str | Path) -> FeaturesCacheBundle:
    d = Path(in_dir)
    meta = FeaturesMeta.model_validate_json((d / "features_meta.json").read_text(encoding="utf-8"))
    data = np.load(d / "features_cache.npz")
    bundle = FeaturesCacheBundle(
        meta=meta,
        frame_times=data["frame_times"],
        cqt_bass=data["cqt_bass"],
        chroma_other=data["chroma_other"],
        drums_onset_kick=data["drums_onset_kick"],
        drums_onset_snare=data["drums_onset_snare"],
        stem_rms=data["stem_rms"],
        btc_chord_probs=data["btc_chord_probs"],
        beat_activations=data["beat_activations"],
        independent_ref_f0=data["independent_ref_f0"] if "independent_ref_f0" in data else None,
    )
    bundle.validate_arrays()
    return bundle
