"""Stage 4 end-to-end pure-CPU runner: MIDI -> Salamander Grand Piano MP3 + independent audit_report.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

from src.features_schema import load_features_cache
from src.manifest import load_manifest
from src.stage4.audit import audit_midi
from src.stage4.render import render_midi_to_mp3


def run_stage4(
    midi_path: str | Path,
    audit_out_path: str | Path,
    out_mp3_path: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    assets_dir: str | Path = Path.home() / ".cache" / "antigravity_pop2piano" / "assets",
    sfz_path: Optional[str | Path] = None,
    sf2_path: Optional[str | Path] = None,
    skip_render: bool = False,
    strict: bool = True,
) -> Dict[str, object]:
    """Render MIDI (unless skip_render=True) and run independent anti-inflation audit."""
    manifest = load_manifest(manifest_path) if manifest_path else None
    bundle = load_features_cache(cache_dir) if cache_dir else None

    render_info: Optional[Dict[str, object]] = None
    if not skip_render and out_mp3_path is not None:
        render_info = render_midi_to_mp3(
            midi_path=midi_path,
            out_mp3_path=out_mp3_path,
            assets_dir=assets_dir,
            sfz_path=sfz_path,
            sf2_path=sf2_path,
            strict=strict,
        )

    report = audit_midi(
        midi_path=midi_path,
        manifest=manifest,
        features_bundle=bundle,
        render_info=render_info,
        out_json_path=audit_out_path,
        strict=strict,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Pure-CPU Render & Independent Anti-Inflation Audit")
    parser.add_argument("--midi", required=True, help="Path to Stage 3 arrangement .mid")
    parser.add_argument("--audit-out", required=True, help="Output path for audit_report.json")
    parser.add_argument("--out-mp3", default=None, help="Output path for mastered 320 kbps .mp3")
    parser.add_argument("--manifest", default=None, help="Optional Stage 2 manifest.json (for provenance)")
    parser.add_argument("--cache-dir", default=None, help="Optional Stage 1 cache dir (for independent ref F0 audit)")
    parser.add_argument("--assets-dir", default=str(Path.home() / ".cache" / "antigravity_pop2piano" / "assets"))
    parser.add_argument("--sfz-path", default=None, help="Explicit path to Salamander Grand Piano .sfz")
    parser.add_argument("--sf2-path", default=None, help="Explicit path to Salamander Grand Piano .sf2")
    parser.add_argument("--skip-render", action="store_true", help="Run MIDI audit only without MP3 rendering")
    parser.add_argument("--allow-fallback", action="store_true", help="Disable strict mode fallback checks")
    args = parser.parse_args()

    report = run_stage4(
        midi_path=args.midi,
        audit_out_path=args.audit_out,
        out_mp3_path=args.out_mp3,
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        assets_dir=args.assets_dir,
        sfz_path=args.sfz_path,
        sf2_path=args.sf2_path,
        skip_render=args.skip_render,
        strict=not args.allow_fallback,
    )
    print("\n=== Stage 4 Audit Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
