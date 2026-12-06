"""Beat and downbeat activation extraction via CPJKU/beat_this."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from src.manifest import BackendProvenance


def extract_beat_activations(
    audio_path: str,
    device: Optional[str] = None,
    fps: float = 50.0,
    duration_sec: Optional[float] = None,
) -> Tuple[np.ndarray, BackendProvenance]:
    """Run beat_this and return frame-level [T_b, 2] (beat, downbeat) probabilities.

    Tries `File2Frames` first to obtain raw probabilities (preferred for Stage 2
    dynamic programming / BPM soft-prior decoding). Falls back to `File2Beats`
    impulse rasterization at `fps` if frame logits API is unavailable.
    """
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        from beat_this.inference import File2Frames

        predictor = File2Frames(checkpoint_path="final0", device=device)
        beat_logits, downbeat_logits = predictor(str(audio_path))
        beat_p = 1.0 / (1.0 + np.exp(-np.asarray(beat_logits, dtype=np.float32)))
        downbeat_p = 1.0 / (1.0 + np.exp(-np.asarray(downbeat_logits, dtype=np.float32)))
        n = min(len(beat_p), len(downbeat_p))
        activations = np.stack([beat_p[:n], downbeat_p[:n]], axis=1).astype(np.float32)
        notes = "Raw frame-level sigmoid activations from beat_this File2Frames (final0)."
    except Exception:
        from beat_this.inference import File2Beats

        predictor = File2Beats(checkpoint_path="final0", device=device)
        beats, downbeats = predictor(str(audio_path))
        beats = np.asarray(beats, dtype=np.float32)
        downbeats = np.asarray(downbeats, dtype=np.float32)
        max_t = float(duration_sec) if duration_sec else float(max(beats.max(initial=1.0), downbeats.max(initial=1.0)) + 1.0)
        n = max(1, int(np.ceil(max_t * fps)))
        activations = np.zeros((n, 2), dtype=np.float32)
        for t in beats:
            idx = int(round(float(t) * fps))
            if 0 <= idx < n:
                activations[idx, 0] = 1.0
        for t in downbeats:
            idx = int(round(float(t) * fps))
            if 0 <= idx < n:
                activations[idx, 1] = 1.0
        notes = f"Rasterized beat_this File2Beats timestamps at {fps} fps."

    if device == "cuda":
        torch.cuda.empty_cache()

    prov = BackendProvenance(
        name="beat_this",
        version="final0",
        weight_license="mit_with_training_data_notice",
        notes=notes + " MIT license (upstream notes training corpus includes copyrighted recordings).",
    )
    return activations, prov
