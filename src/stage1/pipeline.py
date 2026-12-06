"""Stage 1 GPU perception pipeline: audio -> validated features_cache.npz + features_meta.json."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.features_schema import FeaturesCacheBundle, FeaturesMeta, save_features_cache
from src.manifest import BackendProvenance, Provenance
from src.stage1.audio_features import extract_stem_features
from src.stage1.basic_pitch_onnx import transcribe_basic_pitch_onnx
from src.stage1.beats import extract_beat_activations
from src.stage1.chords_btc import extract_btc_chord_probs
from src.stage1.separator import load_audio_stereo, separate_stems_demucs
from src.stage1.vocal_some import extract_vocal_notes


@dataclass
class Stage1Config:
    audio_path: Path
    out_dir: Path
    source_id: Optional[str] = None
    cache_dir: Path = Path.home() / ".cache" / "antigravity_pop2piano"
    demucs_model: str = "htdemucs"
    vocal_backend: str = "some"  # "some" | "basic-pitch"
    btc_large_voca: bool = True
    strict: bool = True  # v2.1: fail loudly instead of silently degrading SOME / BTC
    feature_sr: int = 22050
    hop_length: int = 256
    device: Optional[str] = None


def _compute_effective_license_tier(backends: Dict[str, BackendProvenance]) -> str:
    tiers = {b.weight_license for b in backends.values()}
    if tiers.issubset({"permissive"}):
        return "permissive"
    return "research_and_personal_only"


def run_stage1(cfg: Stage1Config) -> Tuple[Path, Path, Dict[str, object]]:
    """Execute full Stage 1 perception and write validated features cache."""
    t0 = time.time()
    timings: Dict[str, float] = {}
    backends: Dict[str, BackendProvenance] = {}

    source_id = cfg.source_id or cfg.audio_path.stem

    s = time.time()
    wav_stereo, sr, duration_sec = load_audio_stereo(cfg.audio_path, target_sr=44100)
    timings["load_audio"] = round(time.time() - s, 2)

    s = time.time()
    stems, stem_sr, sep_prov = separate_stems_demucs(
        wav_stereo, sr, model_name=cfg.demucs_model, device=cfg.device
    )
    backends["separator"] = sep_prov
    timings["source_separation"] = round(time.time() - s, 2)

    s = time.time()
    beat_activations, beat_prov = extract_beat_activations(
        str(cfg.audio_path), device=cfg.device, duration_sec=duration_sec
    )
    backends["beat_tracker"] = beat_prov
    timings["beat_this"] = round(time.time() - s, 2)

    s = time.time()
    with tempfile.TemporaryDirectory(prefix="pop2piano_s1_") as tmp_dir:
        some_notes, vocal_prov = extract_vocal_notes(
            stems["vocals"],
            stem_sr,
            cache_dir=cfg.cache_dir,
            work_dir=tmp_dir,
            backend=cfg.vocal_backend,
            fallback_to_basic_pitch=not cfg.strict,
        )
    if cfg.strict and "fallback" in vocal_prov.name.lower():
        raise RuntimeError(f"[STRICT MODE] Vocal backend degraded to {vocal_prov.name}: {vocal_prov.notes}")
    backends["vocal_melody"] = vocal_prov
    timings["vocal_melody"] = round(time.time() - s, 2)

    s = time.time()
    other_notes, other_prov = transcribe_basic_pitch_onnx(
        stems["other"], stem_sr, cache_dir=cfg.cache_dir
    )
    backends["instrument_lead"] = other_prov
    timings["basic_pitch_other"] = round(time.time() - s, 2)

    s = time.time()
    btc_probs, btc_vocab, chord_prov = extract_btc_chord_probs(
        wav_stereo,
        sr,
        cache_dir=cfg.cache_dir,
        use_large_voca=cfg.btc_large_voca,
        device=cfg.device,
        strict=cfg.strict,
    )
    if cfg.strict and "fallback" in chord_prov.name.lower():
        raise RuntimeError(f"[STRICT MODE] Chord backend degraded to {chord_prov.name}: {chord_prov.notes}")
    backends["chord_recognition"] = chord_prov
    timings["btc_chords"] = round(time.time() - s, 2)

    s = time.time()
    feats = extract_stem_features(
        stems,
        orig_sr=stem_sr,
        feature_sr=cfg.feature_sr,
        hop_length=cfg.hop_length,
        compute_ref_f0=True,
    )
    timings["acoustic_features"] = round(time.time() - s, 2)

    provenance = Provenance(
        code_license="MIT",
        effective_output_license_tier=_compute_effective_license_tier(backends),
        backends=backends,
    )

    meta = FeaturesMeta(
        source_id=source_id,
        audio_duration_sec=round(duration_sec, 4),
        feature_sr=cfg.feature_sr,
        hop_length=cfg.hop_length,
        btc_chord_vocab=btc_vocab,
        some_raw_notes=some_notes,
        basic_pitch_other_notes=other_notes,
        independent_ref_f0_tracker="librosa.yin",
        provenance=provenance,
    )

    bundle = FeaturesCacheBundle(
        meta=meta,
        frame_times=feats["frame_times"],
        cqt_bass=feats["cqt_bass"],
        chroma_other=feats["chroma_other"],
        drums_onset_kick=feats["drums_onset_kick"],
        drums_onset_snare=feats["drums_onset_snare"],
        stem_rms=feats["stem_rms"],
        btc_chord_probs=btc_probs,
        beat_activations=beat_activations,
        independent_ref_f0=feats.get("independent_ref_f0"),
    )

    npz_path, meta_path = save_features_cache(bundle, cfg.out_dir)
    timings["total_sec"] = round(time.time() - t0, 2)

    summary = {
        "source_id": source_id,
        "duration_sec": round(duration_sec, 2),
        "strict": cfg.strict,
        "npz_path": str(npz_path),
        "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
        "meta_path": str(meta_path),
        "n_frames": int(len(bundle.frame_times)),
        "btc_probs_shape": list(bundle.btc_chord_probs.shape),
        "beat_activations_shape": list(bundle.beat_activations.shape),
        "vocal_notes_count": len(some_notes),
        "other_notes_count": len(other_notes),
        "effective_output_license_tier": provenance.effective_output_license_tier,
        "backends": {k: {"name": v.name, "weight_license": v.weight_license} for k, v in backends.items()},
        "timings_sec": timings,
    }
    return npz_path, meta_path, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 GPU Perception -> features_cache.npz")
    parser.add_argument("--audio", required=True, help="Path to input audio file (.mp3/.wav/.flac)")
    parser.add_argument("--out-dir", required=True, help="Output directory for features_cache.npz & features_meta.json")
    parser.add_argument("--source-id", default=None, help="Optional logical track identifier (defaults to file stem)")
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "antigravity_pop2piano"))
    parser.add_argument("--hq-stems", action="store_true", help="Use htdemucs_ft instead of htdemucs")
    parser.add_argument("--vocal-backend", choices=["some", "basic-pitch"], default="some")
    parser.add_argument("--small-voca", action="store_true", help="Use 25-chord BTC instead of 170-chord large voca")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow silent fallback if SOME or BTC fails")
    parser.add_argument("--device", default=None, help="Force cuda or cpu")
    args = parser.parse_args()

    cfg = Stage1Config(
        audio_path=Path(args.audio),
        out_dir=Path(args.out_dir),
        source_id=args.source_id,
        cache_dir=Path(args.cache_dir),
        demucs_model="htdemucs_ft" if args.hq_stems else "htdemucs",
        vocal_backend=args.vocal_backend,
        btc_large_voca=not args.small_voca,
        strict=not args.allow_fallback,
        device=args.device,
    )
    _, _, summary = run_stage1(cfg)
    print("\n=== Stage 1 Perception Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
