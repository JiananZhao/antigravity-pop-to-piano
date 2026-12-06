"""BTC-ISMIR19 chord recognition wrapper returning full frame-level probability distributions.

Extracts `btc_chord_probs: float32[T_c, C]` (default 170-chord large vocabulary)
for Stage 2 three-way chord voting (BTC probs + Bass root + Melody strong-beat pitches).
Includes NumPy 2.x and PyTorch 2.6+ (`weights_only=False`) compatibility shims,
plus a clean chroma-template fallback if upstream BTC weights cannot load.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np

from src.manifest import BackendProvenance

BTC_REPO_URL = "https://github.com/jayg996/BTC-ISMIR19.git"

# Fallback 25-chord vocabulary (12 major, 12 minor, N)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FALLBACK_25_VOCAB = [f"{p}:maj" for p in _PITCH_NAMES] + [f"{p}:min" for p in _PITCH_NAMES] + ["N"]


def _ensure_btc_repo(cache_dir: Path) -> Path:
    repo_dir = cache_dir / "repos" / "BTC-ISMIR19"
    if not (repo_dir / "btc_model.py").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", BTC_REPO_URL, str(repo_dir)], check=True)
    return repo_dir


def _fallback_chroma_chord_probs(wav_mono_22k: np.ndarray, hop_length: int = 2048) -> Tuple[np.ndarray, List[str]]:
    """Deterministic 25-chord softmax probability matrix from CQT chroma."""
    chroma = librosa.feature.chroma_cqt(y=wav_mono_22k, sr=22050, hop_length=hop_length)  # [12, T]
    templates = np.zeros((25, 12), dtype=np.float32)
    for root in range(12):
        templates[root, [root, (root + 4) % 12, (root + 7) % 12]] = [1.0, 0.85, 0.85]
        templates[12 + root, [root, (root + 3) % 12, (root + 7) % 12]] = [1.0, 0.85, 0.85]
    templates[24, :] = 0.25  # N (no chord)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True) + 1e-8

    chroma_norm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)
    scores = (templates @ chroma_norm).T * 6.0  # [T, 25], temperature=1/6
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True) + 1e-8
    return probs.astype(np.float32), list(FALLBACK_25_VOCAB)


def extract_btc_chord_probs(
    wav_stereo: np.ndarray,
    orig_sr: int,
    cache_dir: str | Path,
    use_large_voca: bool = True,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, List[str], BackendProvenance]:
    """Run BTC-ISMIR19 and return (probs[T_c, C], vocab, provenance)."""
    import torch
    import torch.nn.functional as F

    arr = np.asarray(wav_stereo, dtype=np.float32)
    mono = arr.mean(axis=0) if arr.ndim == 2 else arr
    if orig_sr != 22050:
        mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=22050)
    mono = np.ascontiguousarray(mono, dtype=np.float32)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    cache_p = Path(cache_dir)
    try:
        if importlib.util.find_spec("mir_eval") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mir_eval"], check=True)
        repo_dir = _ensure_btc_repo(cache_p)
        ckpt_name = "btc_model_large_voca.pt" if use_large_voca else "btc_model.pt"
        ckpt_path = repo_dir / "test" / ckpt_name
        if not ckpt_path.exists():
            raise FileNotFoundError(f"BTC checkpoint missing at {ckpt_path}")

        # NumPy 2.x compatibility shim for legacy BTC code
        if not hasattr(np, "float"):
            np.float = float  # type: ignore[attr-defined]
        if not hasattr(np, "int"):
            np.int = int  # type: ignore[attr-defined]

        repo_str = str(repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import yaml
        from btc_model import BTC_model
        from utils.hparams import HParams
        from utils.mir_eval_modules import idx2chord, idx2voca_chord

        # Load run_config.yaml safely with FullLoader
        cfg_path = repo_dir / "run_config.yaml"
        raw_cfg = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
        config = HParams(**raw_cfg) if isinstance(raw_cfg, dict) else HParams.load(str(cfg_path))
        if use_large_voca:
            config.feature["large_voca"] = True
            config.model["num_chords"] = 170
            idx_map = idx2voca_chord()
        else:
            config.feature["large_voca"] = False
            config.model["num_chords"] = 25
            idx_map = idx2chord

        num_chords = int(config.model["num_chords"])
        vocab = [str(idx_map[i]) for i in range(num_chords)]

        model = BTC_model(config=config.model).to(device)
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        mean = ckpt["mean"]
        std = ckpt["std"]
        model.load_state_dict(ckpt["model"])
        model.eval()

        # BTC CQT feature extraction: sr=22050, hop_length=2048, n_bins=144, bins_per_octave=24
        cqt = np.abs(
            librosa.cqt(
                y=mono,
                sr=22050,
                hop_length=2048,
                n_bins=144,
                bins_per_octave=24,
            )
        )
        feat = np.log(cqt + 1e-6).T.astype(np.float32)  # [T_c, 144]
        feat = (feat - float(mean)) / (float(std) + 1e-8)

        # Slice into 108-frame chunks (BTC default timestep)
        timestep = int(config.model.get("timestep", 108))
        n_frames = feat.shape[0]
        pad_len = (timestep - (n_frames % timestep)) % timestep
        if pad_len > 0:
            feat_pad = np.pad(feat, ((0, pad_len), (0, 0)), mode="constant")
        else:
            feat_pad = feat

        probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(feat_pad), timestep):
                chunk = torch.from_numpy(feat_pad[start : start + timestep]).unsqueeze(0).to(device)
                # Extract raw logits before argmax/CRF
                x = model.self_attn_layers(chunk)
                logits = model.output_layer(x)  # [1, timestep, num_chords]
                probs = F.softmax(logits, dim=-1)[0].detach().cpu().numpy().astype(np.float32)
                probs_list.append(probs)

        all_probs = np.concatenate(probs_list, axis=0)[:n_frames]

        del model, ckpt
        if device == "cuda":
            torch.cuda.empty_cache()

        prov = BackendProvenance(
            name="BTC-ISMIR19",
            version="large_voca_170" if use_large_voca else "majmin_25",
            weight_license="research_only",
            notes="jayg996/BTC-ISMIR19 code is MIT; weights trained on Isophonics/UsPop2002 (research only).",
        )
        return all_probs, vocab, prov
    except Exception as exc:
        probs, vocab = _fallback_chroma_chord_probs(mono, hop_length=2048)
        prov = BackendProvenance(
            name="chroma-template-fallback",
            version="1.0",
            weight_license="permissive",
            notes=f"Fallback from BTC-ISMIR19 due to {type(exc).__name__}: {exc}",
        )
        return probs, vocab, prov
