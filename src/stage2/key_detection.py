"""Stage 2.2: Segmented key detection (handles J-Pop / ballad modulations).

Uses Krumhansl-Schmuckler major/minor profiles over per-bar bass+other chroma
with Viterbi smoothing (strong stay-in-key penalty) so key never chatters,
while genuinely capturing chorus/outro key shifts (e.g., G major -> Ab major).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.manifest import BarInfo, KeySegment

# Krumhansl-Schmuckler key profiles (C major / C minor)
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)

_PC_TO_MAJOR_NAME = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_PC_TO_MINOR_NAME = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


def _build_key_templates() -> np.ndarray:
    """Return [24, 12] L2-normalized zero-mean key templates (0..11 major, 12..23 minor)."""
    templates = np.zeros((24, 12), dtype=np.float32)
    maj = _MAJOR_PROFILE - _MAJOR_PROFILE.mean()
    maj /= np.linalg.norm(maj) + 1e-8
    mn = _MINOR_PROFILE - _MINOR_PROFILE.mean()
    mn /= np.linalg.norm(mn) + 1e-8
    for pc in range(12):
        templates[pc] = np.roll(maj, pc)
        templates[12 + pc] = np.roll(mn, pc)
    return templates


def _cqt_bass_to_chroma(cqt_bass: np.ndarray) -> np.ndarray:
    """Fold [36, T] bass CQT (C1..B3, 12 bins/oct) into [12, T] pitch-class chroma."""
    return cqt_bass[0:12] + cqt_bass[12:24] + cqt_bass[24:36]


def detect_key_segments(
    chroma_other: np.ndarray,
    cqt_bass: np.ndarray,
    frame_times: np.ndarray,
    bars: List[BarInfo],
    duration_sec: float,
    switch_penalty: float = 4.5,
    min_segment_bars: int = 12,
) -> List[KeySegment]:
    """Detect piecewise-constant key segments across the song via Viterbi decoding."""
    templates = _build_key_templates()  # [24, 12]
    bass_chroma = _cqt_bass_to_chroma(cqt_bass)
    # Normalize both chroma streams before combining (bass weighted 1.2x for tonic stability)
    other_n = chroma_other / (np.linalg.norm(chroma_other, axis=0, keepdims=True) + 1e-8)
    bass_n = bass_chroma / (np.linalg.norm(bass_chroma, axis=0, keepdims=True) + 1e-8)
    combined = other_n + 1.2 * bass_n

    if not bars:
        vec = combined.mean(axis=1)
        vec = vec - vec.mean()
        vec /= np.linalg.norm(vec) + 1e-8
        scores = templates @ vec
        best = int(np.argmax(scores))
        pc = best % 12
        mode = "major" if best < 12 else "minor"
        name = _PC_TO_MAJOR_NAME[pc] if mode == "major" else _PC_TO_MINOR_NAME[pc]
        return [
            KeySegment(
                start=0.0,
                end=round(duration_sec, 4),
                key_root=name,
                key_root_pc=pc,
                key_mode=mode,
                confidence=round(float(np.clip((scores[best] + 1.0) / 2.0, 0.0, 1.0)), 4),
            )
        ]

    n_bars = len(bars)
    bar_scores = np.zeros((n_bars, 24), dtype=np.float32)
    for i, bar in enumerate(bars):
        mask = (frame_times >= bar.start) & (frame_times < bar.end)
        if not np.any(mask):
            continue
        vec = combined[:, mask].mean(axis=1)
        vec = vec - vec.mean()
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            bar_scores[i] = templates @ (vec / norm)

    # Viterbi decoding over 24 key states with strong stay-in-key preference
    dp = np.zeros((n_bars, 24), dtype=np.float32)
    back = np.zeros((n_bars, 24), dtype=np.int32)
    dp[0] = bar_scores[0]
    for i in range(1, n_bars):
        prev = dp[i - 1]
        for k in range(24):
            trans = prev - switch_penalty
            trans[k] = prev[k]
            best_prev = int(np.argmax(trans))
            dp[i, k] = trans[best_prev] + bar_scores[i, k]
            back[i, k] = best_prev

    states = [0] * n_bars
    states[-1] = int(np.argmax(dp[-1]))
    for i in range(n_bars - 2, -1, -1):
        states[i] = int(back[i + 1, states[i + 1]])

    # Merge contiguous runs and absorb short runs (< min_segment_bars) into neighbors
    runs: List[Tuple[int, int, int]] = []  # (start_bar, end_bar_excl, state)
    s = 0
    for i in range(1, n_bars + 1):
        if i == n_bars or states[i] != states[s]:
            runs.append((s, i, states[s]))
            s = i

    merged: List[Tuple[int, int, int]] = []
    for run in runs:
        if merged and (run[1] - run[0]) < min_segment_bars:
            prev = merged[-1]
            merged[-1] = (prev[0], run[1], prev[2])
        else:
            merged.append(run)
    if len(merged) > 1 and (merged[0][1] - merged[0][0]) < min_segment_bars:
        merged[1] = (merged[0][0], merged[1][1], merged[1][2])
        merged.pop(0)

    # Re-merge adjacent identical states
    final_runs: List[Tuple[int, int, int]] = []
    for st_b, en_b, k in merged:
        if final_runs and final_runs[-1][2] == k:
            final_runs[-1] = (final_runs[-1][0], en_b, k)
        else:
            final_runs.append((st_b, en_b, k))

    segments: List[KeySegment] = []
    for idx, (st_b, en_b, k) in enumerate(final_runs):
        st_sec = 0.0 if idx == 0 else bars[st_b].start
        en_sec = duration_sec if idx == len(final_runs) - 1 else bars[en_b - 1].end
        pc = k % 12
        mode = "major" if k < 12 else "minor"
        name = _PC_TO_MAJOR_NAME[pc] if mode == "major" else _PC_TO_MINOR_NAME[pc]
        mean_corr = float(np.mean(bar_scores[st_b:en_b, k]))
        conf = float(np.clip((mean_corr + 1.0) / 2.0, 0.0, 1.0))
        segments.append(
            KeySegment(
                start=round(st_sec, 4),
                end=round(en_sec, 4),
                key_root=name,
                key_root_pc=pc,
                key_mode=mode,
                confidence=round(conf, 4),
            )
        )

    return segments
