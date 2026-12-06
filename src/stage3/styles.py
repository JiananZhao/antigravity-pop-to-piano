"""Declarative YAML style profile loader for Stage 3 multi-style arranging."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import yaml

STYLES_DIR = Path(__file__).resolve().parents[2] / "styles"


@dataclass
class StyleProfile:
    name: str = "ballad"
    description: str = ""
    textures_by_tier: Dict[int, str] = field(
        default_factory=lambda: {0: "sparse_open", 1: "broken_8th", 2: "flowing_arpeggio", 3: "climax_sweep"}
    )
    rh_inner_harmony_min_tier: int = 2
    climax_octave_melody: bool = False
    melody_vel_range: Tuple[int, int] = (78, 102)
    bass_vel_range: Tuple[int, int] = (54, 70)
    inner_vel_range: Tuple[int, int] = (44, 58)
    low_bass_midi_cap: int = 52
    low_bass_vel_cap: int = 70
    pedal_release_offset_ms: int = 0
    pedal_press_delay_ms: int = 60
    pedal_enabled: bool = True
    fill_enabled: bool = True
    swing_ratio: float = 0.0


def load_style_profile(style_name_or_path: str | Path) -> StyleProfile:
    """Load a StyleProfile from styles/<name>.yaml or an explicit YAML file path."""
    p = Path(style_name_or_path)
    if not p.exists():
        p = STYLES_DIR / f"{style_name_or_path}.yaml"
    if not p.exists():
        available = sorted(f.stem for f in STYLES_DIR.glob("*.yaml")) if STYLES_DIR.exists() else []
        raise FileNotFoundError(f"Style '{style_name_or_path}' not found. Available: {available}")

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    tiers_raw = raw.get("textures_by_tier", {})
    tiers = {int(k): str(v) for k, v in tiers_raw.items()} if tiers_raw else StyleProfile().textures_by_tier

    return StyleProfile(
        name=str(raw.get("name", p.stem)),
        description=str(raw.get("description", "")),
        textures_by_tier=tiers,
        rh_inner_harmony_min_tier=int(raw.get("rh_inner_harmony_min_tier", 2)),
        climax_octave_melody=bool(raw.get("climax_octave_melody", False)),
        melody_vel_range=tuple(int(x) for x in raw.get("melody_vel_range", [78, 102])),  # type: ignore[arg-type]
        bass_vel_range=tuple(int(x) for x in raw.get("bass_vel_range", [54, 70])),  # type: ignore[arg-type]
        inner_vel_range=tuple(int(x) for x in raw.get("inner_vel_range", [44, 58])),  # type: ignore[arg-type]
        low_bass_midi_cap=int(raw.get("low_bass_midi_cap", 52)),
        low_bass_vel_cap=int(raw.get("low_bass_vel_cap", 70)),
        pedal_release_offset_ms=int(raw.get("pedal_release_offset_ms", 0)),
        pedal_press_delay_ms=int(raw.get("pedal_press_delay_ms", 60)),
        pedal_enabled=bool(raw.get("pedal_enabled", True)),
        fill_enabled=bool(raw.get("fill_enabled", True)),
        swing_ratio=float(raw.get("swing_ratio", 0.0)),
    )
