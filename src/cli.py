"""Unified CLI for antigravity-pop-to-piano (Stage 1 -> Stage 2 -> Stage 3 -> Stage 4).

Supports three workflows:
1. Full end-to-end from audio (strict mode ON by default):
   python3 -m src.cli --audio song.mp3 --out-dir ./out --styles lead_sheet
2. Pure-CPU Stage 2->3->4 from cached Stage 1 features (zero GPU):
   python3 -m src.cli --cache-dir ./stage1_cache --out-dir ./out --styles lead_sheet ballad
3. Instant `--style-only` re-arrangement from an existing manifest.json:
   python3 -m src.cli --manifest ./out/manifest.json --out-dir ./out --styles ballad
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

from src.stage2.pipeline import run_stage2
from src.stage3.pipeline import run_stage3
from src.stage4.pipeline import run_stage4


def main() -> int:
    parser = argparse.ArgumentParser(description="Antigravity Pop-to-Piano Unified Pipeline CLI")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--audio", help="Input audio file (runs Stage 1 GPU -> Stage 2 -> Stage 3 -> Stage 4)")
    src_group.add_argument("--cache-dir", help="Existing Stage 1 features cache dir (pure CPU Stage 2 -> 3 -> 4)")
    src_group.add_argument("--manifest", help="Existing Stage 2 manifest.json (instant --style-only Stage 3 -> 4)")

    parser.add_argument("--out-dir", required=True, help="Output directory for manifest, MIDIs, MP3s, and audits")
    parser.add_argument("--stage1-out-dir", default=None, help="Optional custom directory for Stage 1 cache when using --audio")
    parser.add_argument("--source-id", default=None, help="Optional track identifier")
    parser.add_argument(
        "--styles",
        nargs="+",
        default=["ballad"],
        help="One or more arrangement styles (lead_sheet, ballad, pop_virtuoso, jazz_lounge, classical_nocturne)",
    )
    parser.add_argument("--hq-stems", action="store_true", help="Use htdemucs_ft in Stage 1")
    parser.add_argument("--vocal-backend", choices=["some", "basic-pitch"], default="some")
    parser.add_argument("--assets-dir", default=str(Path.home() / ".cache" / "antigravity_pop2piano" / "assets"))
    parser.add_argument("--sfz-path", default=None, help="Explicit path to Salamander Grand Piano .sfz")
    parser.add_argument("--sf2-path", default=None, help="Explicit path to Salamander Grand Piano .sf2")
    parser.add_argument("--skip-render", action="store_true", help="Export MIDI & audit_report.json without MP3 rendering")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow fallback backends/soundfonts (disables strict mode)")
    args = parser.parse_args()

    strict = not args.allow_fallback
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir: Optional[Path] = Path(args.cache_dir) if args.cache_dir else None
    manifest_path: Optional[Path] = Path(args.manifest) if args.manifest else None

    results: Dict[str, object] = {"strict": strict, "styles": {}}

    if args.audio:
        from src.stage1.pipeline import Stage1Config, run_stage1

        cache_dir = Path(args.stage1_out_dir) if args.stage1_out_dir else (out_dir / "stage1_cache")
        cfg = Stage1Config(
            audio_path=Path(args.audio),
            out_dir=cache_dir,
            source_id=args.source_id,
            demucs_model="htdemucs_ft" if args.hq_stems else "htdemucs",
            vocal_backend=args.vocal_backend,
            strict=strict,
        )
        _, _, s1_summary = run_stage1(cfg)
        results["stage1"] = s1_summary

    if manifest_path is None:
        assert cache_dir is not None
        manifest_path = out_dir / "manifest.json"
        _, s2_summary = run_stage2(cache_dir, manifest_path)
        results["stage2"] = s2_summary

    style_results: Dict[str, object] = {}
    all_passed = True
    for style_name in args.styles:
        mid_path = out_dir / f"arrangement_{style_name}.mid"
        mp3_path = out_dir / f"arrangement_{style_name}.mp3"
        audit_path = out_dir / f"audit_{style_name}.json"

        _, s3_summary = run_stage3(manifest_path, style_name, mid_path)
        s4_report = run_stage4(
            midi_path=mid_path,
            audit_out_path=audit_path,
            out_mp3_path=None if args.skip_render else mp3_path,
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            assets_dir=args.assets_dir,
            sfz_path=args.sfz_path,
            sf2_path=args.sf2_path,
            skip_render=args.skip_render,
            strict=strict,
        )
        if not s4_report.get("passed", False):
            all_passed = False
        style_results[style_name] = {
            "stage3": s3_summary,
            "stage4_passed": s4_report.get("passed"),
            "stage4_failed_gates": s4_report.get("failed_gates"),
            "stage4_metrics": s4_report.get("metrics"),
            "stage4_melody_audit": s4_report.get("melody_anti_inflation_audit"),
            "stage4_render": s4_report.get("render"),
            "audit_json": str(audit_path),
        }

    results["styles"] = style_results
    results["all_passed"] = all_passed
    print("\n=== Pop-to-Piano Pipeline Summary ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
