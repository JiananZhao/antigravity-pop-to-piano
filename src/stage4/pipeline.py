"""Stage 4 pipeline: high-fidelity SFZ piano rendering + independent anti-inflation audit."""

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
    skip_render: bool = False,
) -> Dict[str, object]:
    """Render MIDI -> 320k MP3 (unless skip_render) and emit audit_report.json."""
    manifest = load_manifest(manifest_path) if manifest_path else None
    bundle = load_features_cache(cache_dir) if cache_dir else None

    render_info: Optional[Dict[str, object]] = None
    if not skip_render and out_mp3_path is not None:
        render_info = render_midi_to_mp3(
            midi_path=midi_path,
            out_mp3_path=out_mp3_path,
            assets_dir=assets_dir,
            sfz_path=sfz_path,
        )

    report = audit_midi(
        midi_path=midi_path,
        manifest=manifest,
        features_bundle=bundle,
        render_info=render_info,
        out_json_path=audit_out_path,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Piano Render (-14 LUFS MP3) & Audit Gate")
    parser.add_argument("--midi", required=True, help="Input dual-track .mid from Stage 3")
    parser.add_argument("--audit-out", required=True, help="Output path for audit_report.json")
    parser.add_argument("--out-mp3", default=None, help="Output path for mastered 320 kbps .mp3")
    parser.add_argument("--manifest", default=None, help="Optional Stage 2 manifest.json (for provenance)")
    parser.add_argument("--cache-dir", default=None, help="Optional Stage 1 cache dir (for independent F0 pitch audit)")
    parser.add_argument("--assets-dir", default=str(Path.home() / ".cache" / "antigravity_pop2piano" / "assets"))
    parser.add_argument("--sfz-path", default=None, help="Optional explicit path to Salamander .sfz file")
    parser.add_argument("--skip-render", action="store_true", help="Run MIDI audit only without audio rendering")
    args = parser.parse_args()

    report = run_stage4(
        midi_path=args.midi,
        audit_out_path=args.audit_out,
        out_mp3_path=args.out_mp3,
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        assets_dir=args.assets_dir,
        sfz_path=args.sfz_path,
        skip_render=args.skip_render,
    )
    print("\n=== Stage 4 Audit Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
