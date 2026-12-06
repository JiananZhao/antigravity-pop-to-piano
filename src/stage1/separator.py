"""Source separation wrapper (Demucs htdemucs / htdemucs_ft).

Uses soundfile + librosa for I/O to avoid torchaudio backend issues on Python 3.13 / Colab.
Note on licensing: Demucs code is MIT, but pretrained weights are research-only
(facebookresearch/demucs Issue #327).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

from src.manifest import BackendProvenance


def load_audio_stereo(audio_path: str | Path, target_sr: int = 44100) -> Tuple[np.ndarray, int, float]:
    """Load audio file as stereo float32 [2, N] at target_sr and return (wav, sr, duration_sec)."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # librosa handles mp3, flac, m4a, wav reliably via audioread/soundfile
    wav, sr = librosa.load(str(path), sr=target_sr, mono=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    duration_sec = float(wav.shape[1]) / float(sr)
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr), duration_sec


def separate_stems_demucs(
    wav_stereo: np.ndarray,
    sr: int,
    model_name: str = "htdemucs",
    device: Optional[str] = None,
    save_dir: Optional[str | Path] = None,
) -> Tuple[Dict[str, np.ndarray], int, BackendProvenance]:
    """Separate stereo waveform into {vocals, bass, drums, other} stems via Demucs.

    Args:
        wav_stereo: Stereo float32 array of shape [2, N].
        sr: Sample rate of wav_stereo.
        model_name: Demucs model name ("htdemucs" default, "htdemucs_ft" for --hq-stems).
        device: "cuda" or "cpu" (auto-detected if None).
        save_dir: Optional directory to write temporary stem WAVs via soundfile.

    Returns:
        (stems_dict, model_sr, provenance)
    """
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model(model_name)
    model_sr = int(model.samplerate)
    model.to(device)
    model.eval()

    if sr != model_sr:
        ch0 = librosa.resample(wav_stereo[0], orig_sr=sr, target_sr=model_sr)
        ch1 = librosa.resample(wav_stereo[1], orig_sr=sr, target_sr=model_sr)
        wav_in = np.stack([ch0, ch1], axis=0).astype(np.float32)
    else:
        wav_in = wav_stereo

    wav_t = torch.from_numpy(wav_in).unsqueeze(0).to(device)
    with torch.no_grad():
        sources = apply_model(model, wav_t, device=device, shifts=1, split=True, overlap=0.25)[0]
    sources_np = sources.detach().cpu().numpy().astype(np.float32)

    stems: Dict[str, np.ndarray] = {}
    for idx, name in enumerate(model.sources):
        stems[name] = sources_np[idx]

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, arr in stems.items():
            # soundfile expects [N, C]
            sf.write(str(out_dir / f"{name}.wav"), arr.T, model_sr, subtype="PCM_16")

    del model, wav_t, sources
    if device == "cuda":
        torch.cuda.empty_cache()

    prov = BackendProvenance(
        name=model_name,
        version="demucs-4",
        weight_license="research_only",
        notes="facebookresearch/demucs code is MIT; pretrained weights are scientific/research use only (Issue #327).",
    )
    return stems, model_sr, prov
