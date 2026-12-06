"""Stage 2.1: Tempo map, beat/downbeat grid, and per-bar energy/groove analysis.

Pure CPU — reads only `beat_activations`, `frame_times`, `stem_rms`,
`drums_onset_kick`, and `drums_onset_snare` from `FeaturesCacheBundle`.
Uses a soft BPM prior (no hard [58, 136] clamp) so fast ACG tracks (160-190 BPM)
work while guarding against half-time / double-time octave jumps mid-song.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.manifest import BarInfo, TempoMap, TimeSignatureSegment


def _pick_activation_peaks(prob: np.ndarray, fps: float, thresh: float = 0.35, min_dist_sec: float = 0.22) -> np.ndarray:
    """Pick local maxima from 1D frame activation curve."""
    n = len(prob)
    if n == 0:
        return np.array([], dtype=np.float32)
    min_dist = max(1, int(round(min_dist_sec * fps)))
    peaks: List[int] = []
    for i in range(n):
        v = float(prob[i])
        if v < thresh:
            continue
        left = float(prob[i - 1]) if i > 0 else 0.0
        right = float(prob[i + 1]) if i + 1 < n else 0.0
        if v >= left and v >= right:
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
            elif v > float(prob[peaks[-1]]):
                peaks[-1] = i
    return (np.array(peaks, dtype=np.float32) / float(fps)).astype(np.float32)


def _stabilize_beat_grid(
    raw_beats: np.ndarray,
    raw_downbeats: np.ndarray,
    duration_sec: float,
) -> Tuple[float, List[float], List[float]]:
    """Stabilize raw beat/downbeat timestamps against half/double-time glitches."""
    if len(raw_beats) < 4:
        # Fallback uniform 120 BPM grid
        bpm = 120.0
        step = 0.5
        beats = np.arange(0.0, duration_sec, step)
        downbeats = beats[::4]
        return bpm, [round(float(x), 4) for x in beats], [round(float(x), 4) for x in downbeats]

    ibis = np.diff(raw_beats)
    valid_ibis = ibis[(ibis >= 0.20) & (ibis <= 1.50)]
    if len(valid_ibis) == 0:
        median_ibi = 0.5
    else:
        median_ibi = float(np.median(valid_ibis))

    primary_bpm = float(np.clip(60.0 / max(median_ibi, 1e-4), 30.0, 260.0))

    # Filter out spurious double-time insertions (IBI < 0.62 * median_ibi)
    clean_beats: List[float] = [float(raw_beats[0])]
    for t in raw_beats[1:]:
        dt = float(t) - clean_beats[-1]
        if dt < 0.62 * median_ibi:
            continue
        # If there's a large gap (> 1.65 * median_ibi), linearly interpolate missing beats
        if dt > 1.65 * median_ibi:
            n_sub = max(2, int(round(dt / median_ibi)))
            for k in range(1, n_sub):
                clean_beats.append(clean_beats[-1] + dt / n_sub)
        clean_beats.append(float(t))

    # Infer bar length (beats per bar, default 4; detect 3/4 only if clearly consistent)
    beats_arr = np.array(clean_beats, dtype=np.float64)
    beats_per_bar = 4
    if len(raw_downbeats) >= 4:
        # Map each downbeat to nearest clean beat index
        db_idxs = [int(np.argmin(np.abs(beats_arr - db))) for db in raw_downbeats]
        db_diffs = np.diff(sorted(set(db_idxs)))
        valid_diffs = db_diffs[(db_diffs >= 2) & (db_diffs <= 6)]
        if len(valid_diffs) >= 3:
            mode_val = int(np.bincount(valid_diffs).argmax())
            if mode_val in (3, 4):
                beats_per_bar = mode_val

    # Anchor downbeat phase (0 .. beats_per_bar-1) that maximizes alignment with raw_downbeats
    best_phase = 0
    if len(raw_downbeats) > 0:
        best_score = -1
        tol = 0.25 * median_ibi
        for phase in range(beats_per_bar):
            cand = beats_arr[phase::beats_per_bar]
            score = sum(1 for c in cand if np.min(np.abs(raw_downbeats - c)) <= tol)
            if score > best_score:
                best_score = score
                best_phase = phase

    clean_downbeats = [float(x) for x in beats_arr[best_phase::beats_per_bar]]
    if not clean_downbeats or clean_downbeats[0] > 0.5 * median_ibi:
        # Ensure coverage from the start of the track
        pass

    return (
        round(primary_bpm, 2),
        [round(x, 4) for x in clean_beats],
        [round(x, 4) for x in clean_downbeats],
    )


def build_tempo_and_bars(
    beat_activations: np.ndarray,
    frame_times: np.ndarray,
    stem_rms: np.ndarray,
    drums_onset_kick: np.ndarray,
    drums_onset_snare: np.ndarray,
    duration_sec: float,
    beat_fps: float = 50.0,
) -> Tuple[TempoMap, List[BarInfo]]:
    """Construct TempoMap and per-bar BarInfo list from Stage 1 cache arrays."""
    raw_beats = _pick_activation_peaks(beat_activations[:, 0], fps=beat_fps, thresh=0.35, min_dist_sec=0.22)
    raw_downbeats = _pick_activation_peaks(beat_activations[:, 1], fps=beat_fps, thresh=0.35, min_dist_sec=0.60)

    primary_bpm, beats_sec, downbeats_sec = _stabilize_beat_grid(raw_beats, raw_downbeats, duration_sec)

    # Determine numerator from average beats between downbeats
    numerator = 4
    if len(downbeats_sec) >= 2 and len(beats_sec) >= 4:
        b_arr = np.array(beats_sec)
        counts = [
            int(np.sum((b_arr >= downbeats_sec[i] - 0.05) & (b_arr < downbeats_sec[i + 1] - 0.05)))
            for i in range(min(16, len(downbeats_sec) - 1))
        ]
        counts = [c for c in counts if c in (3, 4, 6)]
        if counts:
            numerator = int(np.bincount(counts).argmax())

    tempo_map = TempoMap(
        primary_bpm=primary_bpm,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        time_signatures=[
            TimeSignatureSegment(start=0.0, end=round(duration_sec, 4), numerator=numerator, denominator=4)
        ],
    )

    # Construct contiguous bar intervals covering [0, duration_sec]
    bar_bounds: List[Tuple[float, float]] = []
    if not downbeats_sec:
        bar_len = (60.0 / primary_bpm) * numerator
        t = 0.0
        while t < duration_sec - 0.1:
            bar_bounds.append((t, min(duration_sec, t + bar_len)))
            t += bar_len
    else:
        if downbeats_sec[0] > 0.25:
            bar_bounds.append((0.0, downbeats_sec[0]))
        for i in range(len(downbeats_sec)):
            st = downbeats_sec[i]
            en = downbeats_sec[i + 1] if i + 1 < len(downbeats_sec) else duration_sec
            if en > st + 0.05:
                bar_bounds.append((st, en))

    # Global thresholds for vocal/other activity and 4-tier energy quantiles
    voc_rms = stem_rms[0]
    other_rms = stem_rms[3]
    total_rms = np.sqrt(np.sum(stem_rms ** 2, axis=0))

    voc_thresh = max(1e-4, float(np.percentile(voc_rms, 90)) * 0.12)
    other_thresh = max(1e-4, float(np.percentile(other_rms, 90)) * 0.10)
    kick_thresh = max(0.5, float(np.percentile(drums_onset_kick, 85)) * 0.50)
    snare_thresh = max(0.5, float(np.percentile(drums_onset_snare, 85)) * 0.50)

    bar_energies: List[float] = []
    bar_stats: List[Tuple[float, float, float, float, float]] = []
    for st, en in bar_bounds:
        mask = (frame_times >= st) & (frame_times < en)
        if not np.any(mask):
            bar_energies.append(0.0)
            bar_stats.append((0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        e_mean = float(np.mean(total_rms[mask]))
        v_ratio = float(np.mean(voc_rms[mask] >= voc_thresh))
        o_ratio = float(np.mean(other_rms[mask] >= other_thresh))
        k_hits = float(np.sum(drums_onset_kick[mask] >= kick_thresh)) / max(en - st, 0.1)
        s_hits = float(np.sum(drums_onset_snare[mask] >= snare_thresh)) / max(en - st, 0.1)
        bar_energies.append(e_mean)
        bar_stats.append((v_ratio, o_ratio, k_hits, s_hits, e_mean))

    e_arr = np.array(bar_energies, dtype=np.float32)
    q25, q55, q82 = np.percentile(e_arr, [25, 55, 82]) if len(e_arr) >= 4 else (0.05, 0.10, 0.15)

    bars: List[BarInfo] = []
    for idx, ((st, en), (v_ratio, o_ratio, k_rate, s_rate, e_mean)) in enumerate(zip(bar_bounds, bar_stats)):
        if e_mean <= q25:
            tier = 0
        elif e_mean <= q55:
            tier = 1
        elif e_mean <= q82:
            tier = 2
        else:
            tier = 3

        drum_rate = k_rate + s_rate
        if drum_rate < 1.0:
            groove = "sparse"
        elif drum_rate >= 6.0:
            groove = "driving"
        elif s_rate > k_rate * 1.4 and drum_rate >= 2.0:
            groove = "syncopated"
        else:
            groove = "steady"

        bars.append(
            BarInfo(
                bar_idx=idx,
                start=round(st, 4),
                end=round(en, 4),
                energy_tier=tier,
                vocal_active_ratio=round(float(np.clip(v_ratio, 0.0, 1.0)), 4),
                other_active_ratio=round(float(np.clip(o_ratio, 0.0, 1.0)), 4),
                drum_groove=groove,
            )
        )

    return tempo_map, bars
