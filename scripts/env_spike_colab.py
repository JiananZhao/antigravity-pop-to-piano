"""Step 0A Environment Spike for Google Colab T4 (Python 3.13 compatible).

Verifies that all Stage 1 perception components can be installed and executed
cleanly in the same Python runtime WITHOUT TensorFlow:
  1. htdemucs (via demucs Python API + soundfile, bypassing torchaudio.save)
  2. beat_this (CPJKU/beat_this)
  3. SOME (openvpi/SOME)
  4. Basic Pitch ONNX (via onnxruntime directly, zero TensorFlow)
  5. BTC-ISMIR19 (jayg996/BTC-ISMIR19)

Usage:
  python scripts/env_spike_colab.py --audio /path/to/test.mp3 --out-dir ./spike_out
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def check_step(name: str, fn) -> Dict[str, Any]:
    t0 = time.time()
    try:
        info = fn()
        return {"status": "ok", "elapsed_sec": round(time.time() - t0, 2), "info": info}
    except Exception as exc:
        return {"status": "error", "elapsed_sec": round(time.time() - t0, 2), "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0A Colab Python 3.13 Environment Spike")
    parser.add_argument("--audio", required=True, help="Path to a test audio file (.mp3/.wav)")
    parser.add_argument("--out-dir", default="./spike_out", help="Output directory for spike_report.json")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip/git installation checks")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise FileNotFoundError(f"Test audio not found: {audio_path}")

    report: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "audio": audio_path.name,
        "steps": {},
    }

    if not args.skip_install:
        run_cmd([
            sys.executable, "-m", "pip", "install", "-q",
            "pydantic>=2.6", "PyYAML", "soundfile", "librosa", "mido",
            "onnxruntime", "demucs",
            "git+https://github.com/CPJKU/beat_this.git",
        ])

    def _check_torch_onnx():
        import torch
        import onnxruntime as ort
        tf_installed = False
        try:
            import tensorflow  # noqa: F401
            tf_installed = True
        except ImportError:
            pass
        return {
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "onnxruntime": ort.__version__,
            "ort_providers": ort.get_available_providers(),
            "tensorflow_present": tf_installed,
        }

    report["steps"]["runtime_and_onnx"] = check_step("runtime_and_onnx", _check_torch_onnx)

    def _check_htdemucs():
        import torch
        import soundfile as sf
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = get_model("htdemucs").to(device).eval()
        clip_wav = out_dir / "spike_clip_5s.wav"
        subprocess.check_call(
            ["ffmpeg", "-y", "-i", str(audio_path), "-t", "5", "-ar", str(model.samplerate), "-ac", "2", str(clip_wav)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        wav_np, _ = sf.read(clip_wav, dtype="float32")
        wav_t = torch.from_numpy(wav_np.T).unsqueeze(0).to(device)
        with torch.no_grad():
            stems = apply_model(model, wav_t, device=device, shifts=1, split=True, overlap=0.25)[0]
        shapes = {name: list(stems[i].shape) for i, name in enumerate(model.sources)}
        del model, stems, wav_t
        if device == "cuda":
            torch.cuda.empty_cache()
        return {"device": device, "stem_shapes": shapes}

    report["steps"]["htdemucs_smoke"] = check_step("htdemucs_smoke", _check_htdemucs)

    def _check_beat_this():
        from beat_this.inference import File2Beats
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        f2b = File2Beats(checkpoint_path="final0", device=device, dbn=False)
        beats, downbeats = f2b(str(out_dir / "spike_clip_5s.wav"))
        return {"beats_5s": len(beats), "downbeats_5s": len(downbeats)}

    report["steps"]["beat_this_smoke"] = check_step("beat_this_smoke", _check_beat_this)

    def _check_basic_pitch_onnx():
        import urllib.request
        import onnxruntime as ort

        onnx_path = out_dir / "basic_pitch_nmp.onnx"
        if not onnx_path.exists():
            url = "https://raw.githubusercontent.com/spotify/basic-pitch/main/basic_pitch/saved_models/icassp_2022/nmp.onnx"
            urllib.request.urlretrieve(url, onnx_path)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return {
            "onnx_bytes": onnx_path.stat().st_size,
            "inputs": [(i.name, i.shape) for i in sess.get_inputs()],
            "outputs": [(o.name, o.shape) for o in sess.get_outputs()],
        }

    report["steps"]["basic_pitch_onnx_smoke"] = check_step("basic_pitch_onnx_smoke", _check_basic_pitch_onnx)

    def _check_btc_repo():
        btc_dir = out_dir / "BTC-ISMIR19"
        if not btc_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/jayg996/BTC-ISMIR19.git", str(btc_dir)])
        ckpts = sorted(str(p.relative_to(btc_dir)) for p in btc_dir.rglob("*.pth"))
        return {"btc_cloned": True, "checkpoints_found": ckpts}

    report["steps"]["btc_repo_check"] = check_step("btc_repo_check", _check_btc_repo)

    def _check_some_repo():
        some_dir = out_dir / "SOME"
        if not some_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/openvpi/SOME.git", str(some_dir)])
        return {"some_cloned": True, "infer_py_exists": (some_dir / "infer.py").exists()}

    report["steps"]["some_repo_check"] = check_step("some_repo_check", _check_some_repo)

    report_path = out_dir / "spike_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Step 0A Environment Spike Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
