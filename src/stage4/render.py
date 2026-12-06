"""High-fidelity MIDI-to-MP3 piano rendering & -14 LUFS concert-hall mastering.

Enforces (v2.1):
- Priority 1: `sfizz_render --use-eot` + Salamander Grand Piano V3 SFZ (`stdout/stderr=DEVNULL`).
- Priority 2: `fluidsynth` + Salamander Grand Piano V3 SF2 (16 velocity layers Yamaha C5).
- In `strict=True` mode (default), refuses silent fallback to `FluidR3_GM.sf2`.
- Warm concert-hall stereo reverb + EBU R128 `-14 LUFS / -1.0 dBTP` loudness normalization -> 320 kbps MP3.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

import mido
import soundfile as sf

from src.stage4.assets import (
    ensure_salamander_sf2,
    ensure_salamander_sfz,
    find_fluidsynth_and_sf2,
    find_sfizz_render,
)


def _probe_audio_duration(path: Path) -> float:
    """Measure audio duration via ffprobe (falls back to soundfile for WAV)."""
    if path.suffix.lower() == ".wav":
        info = sf.info(str(path))
        return float(info.duration)
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip())
    return 0.0


def render_midi_to_mp3(
    midi_path: str | Path,
    out_mp3_path: str | Path,
    assets_dir: str | Path = Path.home() / ".cache" / "antigravity_pop2piano" / "assets",
    sfz_path: Optional[str | Path] = None,
    sf2_path: Optional[str | Path] = None,
    sample_rate: int = 44100,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
    keep_wav_path: Optional[str | Path] = None,
    strict: bool = True,
) -> Dict[str, object]:
    """Render MIDI to high-fidelity mastered 320 kbps MP3 using Salamander Grand Piano V3."""
    mid_p = Path(midi_path)
    mp3_p = Path(out_mp3_path)
    mp3_p.parent.mkdir(parents=True, exist_ok=True)

    if not mid_p.exists():
        raise FileNotFoundError(f"MIDI file not found: {mid_p}")

    midi_dur = float(mido.MidiFile(str(mid_p)).length)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for mastering and 320 kbps MP3 export")

    with tempfile.TemporaryDirectory(prefix="pop2piano_s4_") as tmp_dir:
        raw_wav = Path(tmp_dir) / "raw_piano.wav"
        renderer_used = ""

        sfizz = find_sfizz_render()
        fs = shutil.which("fluidsynth")

        if sfizz and not sf2_path:
            sfz_file = Path(sfz_path) if sfz_path else ensure_salamander_sfz(assets_dir)
            cmd = [
                sfizz,
                "--sfz",
                str(sfz_file),
                "--midi",
                str(mid_p),
                "--wav",
                str(raw_wav),
                "--samplerate",
                str(sample_rate),
                "--use-eot",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.returncode != 0 or not raw_wav.exists():
                raise RuntimeError(f"sfizz_render failed (exit={proc.returncode}) for {mid_p}")
            renderer_used = f"sfizz_render ({sfz_file.name})"
        elif fs:
            if sf2_path:
                chosen_sf2 = Path(sf2_path)
            else:
                try:
                    chosen_sf2 = ensure_salamander_sf2(assets_dir)
                except Exception as exc:
                    if strict:
                        raise RuntimeError(
                            f"[STRICT MODE] Failed to load Salamander Grand Piano V3 SF2 ({exc}). "
                            "Refusing silent fallback to FluidR3_GM.sf2."
                        ) from exc
                    _, fallback_sf2 = find_fluidsynth_and_sf2()
                    if fallback_sf2 is None:
                        raise RuntimeError("No fallback SF2 available for fluidsynth.") from exc
                    chosen_sf2 = fallback_sf2
            cmd = [
                fs,
                "-ni",
                "-g",
                "0.85",
                "-F",
                str(raw_wav),
                "-r",
                str(sample_rate),
                str(chosen_sf2),
                str(mid_p),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.returncode != 0 or not raw_wav.exists():
                raise RuntimeError(f"fluidsynth failed (exit={proc.returncode}) for {mid_p}")
            renderer_used = f"fluidsynth ({chosen_sf2.name})"
        else:
            raise RuntimeError(
                "Neither sfizz_render nor fluidsynth found. Install fluidsynth (recommended) or sfizz."
            )

        raw_dur = _probe_audio_duration(raw_wav)

        af_chain = (
            "aecho=0.8:0.88:42|78:0.18|0.12,"
            f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=14:linear=true"
        )
        ff_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            af_chain,
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(mp3_p),
        ]
        ff_proc = subprocess.run(ff_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ff_proc.returncode != 0 or not mp3_p.exists():
            raise RuntimeError(f"ffmpeg mastering failed (exit={ff_proc.returncode}) for {mp3_p}")

        if keep_wav_path is not None:
            keep_p = Path(keep_wav_path)
            keep_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw_wav, keep_p)

    mp3_dur = _probe_audio_duration(mp3_p)
    dur_ok = bool(mp3_dur > 0.5 and abs(mp3_dur - midi_dur) <= max(6.0, 0.08 * midi_dur))

    return {
        "renderer": renderer_used,
        "midi_duration_sec": round(midi_dur, 2),
        "raw_wav_duration_sec": round(raw_dur, 2),
        "mp3_duration_sec": round(mp3_dur, 2),
        "mp3_size_mb": round(mp3_p.stat().st_size / (1024 * 1024), 2),
        "duration_verified": dur_ok,
        "output_mp3": str(mp3_p),
    }
