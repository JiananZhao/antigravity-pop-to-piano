"""SFZ renderer (sfizz_render) and Salamander Grand Piano V3 asset discovery / setup."""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

SALAMANDER_URL = (
    "https://archive.org/download/SalamanderGrandPianoV3/SalamanderGrandPianoV3_44.1khz16bit.tar.xz"
)


def find_sfizz_render() -> Optional[str]:
    """Locate sfizz_render executable on PATH or common install locations."""
    found = shutil.which("sfizz_render")
    if found:
        return found
    for cand in ("/usr/bin/sfizz_render", "/usr/local/bin/sfizz_render"):
        if Path(cand).exists():
            return cand
    return None


def find_salamander_sfz(search_dirs: Tuple[Path, ...]) -> Optional[Path]:
    """Search candidate directories for a Salamander Grand Piano .sfz file."""
    for base in search_dirs:
        if not base.exists():
            continue
        for sfz in sorted(base.rglob("*.sfz")):
            if "salamander" in sfz.name.lower() or "salamander" in str(sfz.parent).lower():
                return sfz
    return None


def ensure_salamander_sfz(assets_dir: str | Path, extra_search_dirs: Tuple[str | Path, ...] = ()) -> Path:
    """Locate or download Salamander Grand Piano V3 SFZ (CC-BY-3.0) into assets_dir."""
    base = Path(assets_dir)
    base.mkdir(parents=True, exist_ok=True)
    search_dirs = tuple([base] + [Path(d) for d in extra_search_dirs])

    existing = find_salamander_sfz(search_dirs)
    if existing is not None:
        return existing

    archive_path = base / "SalamanderGrandPianoV3_44.1khz16bit.tar.xz"
    if not archive_path.exists():
        urllib.request.urlretrieve(SALAMANDER_URL, str(archive_path))

    extract_dir = base / "SalamanderGrandPianoV3"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:xz") as tf:
        tf.extractall(extract_dir)

    sfz = find_salamander_sfz((extract_dir,))
    if sfz is None:
        # Fallback to any .sfz in extract_dir
        any_sfz = sorted(extract_dir.rglob("*.sfz"))
        if not any_sfz:
            raise RuntimeError(f"Downloaded Salamander archive but found no .sfz in {extract_dir}")
        sfz = any_sfz[0]
    return sfz


def find_fluidsynth_and_sf2() -> Tuple[Optional[str], Optional[Path]]:
    """Fallback check for fluidsynth + system GM SoundFont."""
    fs = shutil.which("fluidsynth")
    if not fs:
        return None, None
    for cand in (
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
    ):
        if cand.exists():
            return fs, cand
    return fs, None
