"""Piano renderer (sfizz_render / fluidsynth) and Salamander Grand Piano V3 asset discovery / setup.

Supports:
1. `sfizz_render` + Salamander Grand Piano V3 SFZ (CC-BY-3.0)
2. `fluidsynth` + Salamander Grand Piano V3 SF2 (Public Domain, 16 velocity layers Yamaha C5)
In `strict=True` mode (v2.1 default), `FluidR3_GM.sf2` fallback is forbidden.
"""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

SALAMANDER_SFZ_URL = (
    "https://archive.org/download/SalamanderGrandPianoV3/SalamanderGrandPianoV3_44.1khz16bit.tar.xz"
)
SALAMANDER_SF2_URL = (
    "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz"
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
    """Locate or download Salamander Grand Piano V3 SFZ into assets_dir."""
    base = Path(assets_dir)
    base.mkdir(parents=True, exist_ok=True)
    search_dirs = tuple([base] + [Path(d) for d in extra_search_dirs])

    existing = find_salamander_sfz(search_dirs)
    if existing is not None:
        return existing

    archive_path = base / "SalamanderGrandPianoV3_44.1khz16bit.tar.xz"
    if not archive_path.exists():
        urllib.request.urlretrieve(SALAMANDER_SFZ_URL, str(archive_path))

    extract_dir = base / "SalamanderGrandPianoV3"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:xz") as tf:
        tf.extractall(extract_dir)

    sfz = find_salamander_sfz((extract_dir,))
    if sfz is None:
        any_sfz = sorted(extract_dir.rglob("*.sfz"))
        if not any_sfz:
            raise RuntimeError(f"Downloaded Salamander SFZ archive but found no .sfz in {extract_dir}")
        sfz = any_sfz[0]
    return sfz


def find_salamander_sf2(search_dirs: Tuple[Path, ...]) -> Optional[Path]:
    """Search candidate directories for a Salamander Grand Piano .sf2 SoundFont."""
    for base in search_dirs:
        if not base.exists():
            continue
        for sf2 in sorted(base.rglob("*.sf2")):
            if "salamander" in sf2.name.lower() or "salamander" in str(sf2.parent).lower():
                return sf2
    return None


def ensure_salamander_sf2(assets_dir: str | Path, extra_search_dirs: Tuple[str | Path, ...] = ()) -> Path:
    """Locate or download Salamander Grand Piano V3 SF2 (Public Domain) into assets_dir."""
    base = Path(assets_dir)
    base.mkdir(parents=True, exist_ok=True)
    search_dirs = tuple([base] + [Path(d) for d in extra_search_dirs])

    existing = find_salamander_sf2(search_dirs)
    if existing is not None:
        return existing

    archive_path = base / "SalamanderGrandPiano-SF2-V3+20200602.tar.xz"
    if not archive_path.exists():
        print(f"Downloading Salamander Grand Piano V3 SF2 to {archive_path} ...", flush=True)
        urllib.request.urlretrieve(SALAMANDER_SF2_URL, str(archive_path))

    extract_dir = base / "SalamanderGrandPianoSF2"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:xz") as tf:
        tf.extractall(extract_dir)

    sf2 = find_salamander_sf2((extract_dir,))
    if sf2 is None:
        any_sfz = sorted(extract_dir.rglob("*.sf2"))
        if not any_sfz:
            raise RuntimeError(f"Downloaded Salamander SF2 archive but found no .sf2 in {extract_dir}")
        sf2 = any_sfz[0]
    return sf2


def find_fluidsynth_and_sf2() -> Tuple[Optional[str], Optional[Path]]:
    """Fallback check for fluidsynth + system GM SoundFont (only used when strict=False)."""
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
