"""Pluggable vocal melody extractor: openvpi/SOME (default) with Basic Pitch ONNX fallback.

Note on licensing:
- openvpi/SOME source code is MIT; pretrained model files are CC BY-NC-SA 4.0.
- basic-pitch-onnx is Apache-2.0.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import mido
import numpy as np
import soundfile as sf

from src.features_schema import RawNoteEvent
from src.manifest import BackendProvenance
from src.stage1.basic_pitch_onnx import transcribe_basic_pitch_onnx

SOME_REPO_URL = "https://github.com/openvpi/SOME.git"
SOME_RELEASE_API = "https://api.github.com/repos/openvpi/SOME/releases/tags/v1.0.0-baseline"


def _ensure_some_repo_and_ckpt(cache_dir: Path) -> Tuple[Path, Path]:
    """Clone openvpi/SOME and download v1.0.0-baseline checkpoint zip if absent."""
    repo_dir = cache_dir / "repos" / "SOME"
    if not (repo_dir / "infer.py").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", SOME_REPO_URL, str(repo_dir)], check=True)

    ckpt_dir = cache_dir / "models" / "some_v1_baseline"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    existing_ckpts = list(ckpt_dir.rglob("*.ckpt"))
    if existing_ckpts:
        return repo_dir, existing_ckpts[0]

    req = urllib.request.Request(SOME_RELEASE_API, headers={"User-Agent": "antigravity-pop-to-piano"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = release.get("assets", [])
    zip_asset = next(
        (a for a in assets if str(a.get("name", "")).lower().endswith(".zip")),
        None,
    )
    if zip_asset is None:
        raise RuntimeError(f"No .zip checkpoint asset found in SOME release v1.0.0-baseline: {assets}")

    zip_path = ckpt_dir / str(zip_asset["name"])
    if not zip_path.exists():
        urllib.request.urlretrieve(str(zip_asset["browser_download_url"]), str(zip_path))

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ckpt_dir)

    ckpts = list(ckpt_dir.rglob("*.ckpt"))
    if not ckpts:
        raise RuntimeError(f"Extracted SOME archive {zip_path} but found no .ckpt file")
    return repo_dir, ckpts[0]


def _parse_midi_to_raw_notes(midi_path: Path, default_confidence: float = 0.85) -> List[RawNoteEvent]:
    """Parse a monophonic/polyphonic MIDI file into sorted RawNoteEvent list."""
    mid = mido.MidiFile(str(midi_path))
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000  # default 120 BPM

    merged = mido.merge_tracks(mid.tracks)
    cur_sec = 0.0
    active: dict[int, Tuple[float, int]] = {}
    events: List[RawNoteEvent] = []

    for msg in merged:
        if msg.time > 0:
            cur_sec += float(mido.tick2second(msg.time, ticks_per_beat, tempo))
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            if msg.note in active:
                st, vel = active.pop(msg.note)
                if cur_sec > st and 21 <= msg.note <= 108:
                    events.append(
                        RawNoteEvent(
                            start=round(st, 4),
                            end=round(cur_sec, 4),
                            pitch=int(msg.note),
                            confidence=default_confidence,
                            velocity=round(vel / 127.0, 4),
                        )
                    )
            active[msg.note] = (cur_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                st, vel = active.pop(msg.note)
                if cur_sec > st and 21 <= msg.note <= 108:
                    events.append(
                        RawNoteEvent(
                            start=round(st, 4),
                            end=round(cur_sec, 4),
                            pitch=int(msg.note),
                            confidence=default_confidence,
                            velocity=round(vel / 127.0, 4),
                        )
                    )

    events.sort(key=lambda e: (e.start, -e.pitch))
    return events


def extract_vocal_notes(
    vocals_wav: np.ndarray,
    sr: int,
    cache_dir: str | Path,
    work_dir: str | Path,
    backend: str = "some",
    fallback_to_basic_pitch: bool = True,
) -> Tuple[List[RawNoteEvent], BackendProvenance]:
    """Extract vocal MIDI notes using SOME (default) or Basic Pitch ONNX."""
    if backend == "basic-pitch":
        return transcribe_basic_pitch_onnx(vocals_wav, sr, cache_dir)

    cache_p = Path(cache_dir)
    work_p = Path(work_dir)
    work_p.mkdir(parents=True, exist_ok=True)
    vocals_path = work_p / "vocals_for_some.wav"
    out_midi = work_p / "vocals_some.mid"

    # Write mono/stereo wav safely via soundfile
    arr = np.asarray(vocals_wav, dtype=np.float32)
    sf.write(str(vocals_path), arr.T if arr.ndim == 2 else arr, sr, subtype="PCM_16")

    try:
        missing_deps = [pip_name for mod, pip_name in (("lightning", "lightning"), ("click", "click"), ("pretty_midi", "pretty_midi"), ("parselmouth", "praat-parselmouth")) if importlib.util.find_spec(mod) is None]
        if missing_deps:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_deps], check=True)
        repo_dir, ckpt_path = _ensure_some_repo_and_ckpt(cache_p)
        cmd = [
            sys.executable,
            str(repo_dir / "infer.py"),
            "--model",
            str(ckpt_path),
            "--wav",
            str(vocals_path),
            "--out",
            str(out_midi),
        ]
        # Some versions of SOME infer.py write <wav_stem>.mid next to wav if --out is unsupported
        proc = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            # Retry without --out flag (upstream default CLI)
            cmd_alt = [
                sys.executable,
                str(repo_dir / "infer.py"),
                "--model",
                str(ckpt_path),
                "--wav",
                str(vocals_path),
            ]
            proc2 = subprocess.run(cmd_alt, cwd=str(repo_dir), capture_output=True, text=True)
            if proc2.returncode != 0:
                raise RuntimeError(f"SOME infer.py failed:\n{proc2.stderr[-800:]}")
            alt_midi = vocals_path.with_suffix(".mid")
            if alt_midi.exists():
                out_midi = alt_midi

        if not out_midi.exists():
            # Search work_p for any generated .mid
            mids = list(work_p.glob("*.mid"))
            if not mids:
                raise RuntimeError("SOME completed without producing a .mid file")
            out_midi = mids[0]

        notes = _parse_midi_to_raw_notes(out_midi)
        prov = BackendProvenance(
            name="SOME",
            version="v1.0.0-baseline",
            weight_license="cc_by_nc_sa_4_0",
            notes="openvpi/SOME code is MIT; pretrained weights apply CC BY-NC-SA 4.0.",
        )
        return notes, prov
    except Exception as exc:
        if not fallback_to_basic_pitch:
            raise
        notes, bp_prov = transcribe_basic_pitch_onnx(vocals_wav, sr, cache_dir)
        bp_prov.notes = (bp_prov.notes or "") + f" (Fallback from SOME due to: {type(exc).__name__}: {exc})"
        return notes, bp_prov
