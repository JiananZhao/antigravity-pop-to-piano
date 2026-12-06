"""High-fidelity MIDI-to-MP3 piano rendering & -14 LUFS concert-hall mastering.

Enforces:
- `sfizz_render --use-eot` with `stdout=DEVNULL, stderr=DEVNULL` (prevents notebook log floods).
- Warm concert-hall stereo reverb + EBU R128 `-14 LUFS / -1.0 dBTP` loudness normalization.
- 320 kbps MP3 export + output duration sanity check against MIDI duration.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

import mido
import soundfile as sf

from src.stage4.assets import ensure_salamander_sfz, find_fluidsynth_and_sf2, find_sfizz_render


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
    sample_rate: int = 44100,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
    keep_wav_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Render MIDI to high-fidelity mastered 320 kbps MP3."""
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
        if sfizz:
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
        else:
            fs, sf2 = find_fluidsynth_and_sf2()
            if not fs or not sf2:
                raise RuntimeError(
                    "Neither sfizz_render nor fluidsynth+FluidR3_GM.sf2 found. "
                    "Install sfizz or fluidsynth + fluid-soundfont-gm."
                )
            cmd = [
                fs,
                "-ni",
                "-F",
                str(raw_wav),
                "-r",
                str(sample_rate),
                str(sf2),
                str(mid_p),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.returncode != 0 or not raw_wav.exists():
                raise RuntimeError(f"fluidsynth failed (exit={proc.returncode}) for {mid_p}")
            renderer_used = f"fluidsynth ({sf2.name})"

        raw_dur = _probe_audio_duration(raw_wav)

        # Concert hall ambience + EBU R128 -14 LUFS / -1.0 dBTP mastering -> 320 kbps MP3
        af_chain = (
            "aecho=0.85:0.88:42|78:0.22|0.14,"
            "highpass=f=28,"
            f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=11"
        )
        ff_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            af_chain,
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-b:a",
            "320k",
            str(mp3_p),
        ]
        ff_proc = subprocess.run(ff_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if ff_proc.returncode != 0 or not mp3_p.exists():
            raise RuntimeError(f"ffmpeg mastering failed:\n{ff_proc.stderr[-600:]}")

        if keep_wav_path is not None:
            wav_dst = Path(keep_wav_path)
            wav_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw_wav, wav_dst)

    mp3_dur = _probe_audio_duration(mp3_p)
    duration_ok = (mp3_dur >= max(1.0, midi_dur * 0.90)) if midi_dur > 0 else (mp3_dur > 0)

    return {
        "renderer": renderer_used,
        "midi_duration_sec": round(midi_dur, 2),
        "raw_wav_duration_sec": round(raw_dur, 2),
        "mp3_duration_sec": round(mp3_dur, 2),
        "mp3_size_mb": round(mp3_p.stat().st_size / (1024 * 1024), 2),
        "duration_verified": bool(duration_ok),
        "output_mp3": str(mp3_p),
    }
