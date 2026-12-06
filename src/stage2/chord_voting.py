"""Stage 2.4: Three-way chord voting (BTC posterior + Bass CQT + Melody) & discrete bass notes.

Operates on half-bar slots (bar_idx, half_idx in {0, 1}) with Viterbi smoothing
to eliminate beat-to-beat chord chatter while preserving real slash chords (e.g. G/B, D/F#).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.manifest import (
    NOTE_NAME_TO_PC,
    BarInfo,
    BassNote,
    ChordEvent,
    ChordQuality,
    KeySegment,
    MelodyNote,
)

PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Canonical chord templates over 12 pitch classes
QUALITY_INTERVALS: Dict[ChordQuality, Tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "sus4": (0, 5, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "add9": (0, 2, 4, 7),
    "N": (),
}

# Candidate vocabulary for Viterbi decoding: 12 roots x 6 core qualities + N = 73 states
_CAND_QUALITIES: Tuple[ChordQuality, ...] = ("maj", "min", "maj7", "min7", "dom7", "sus4")
CANDIDATE_CHORDS: List[Tuple[int, ChordQuality]] = [
    (root, q) for root in range(12) for q in _CAND_QUALITIES
] + [(0, "N")]


def _parse_btc_label(label: str) -> Tuple[int, ChordQuality]:
    """Map Harte/BTC chord label (25 or 170 voca) into (root_pc, canonical ChordQuality)."""
    s = label.strip()
    if not s or s in ("N", "X", "None"):
        return 0, "N"
    # Strip bass inversion suffix if present (bass is voted separately from cqt_bass)
    base = s.split("/")[0]
    if ":" in base:
        root_str, qual_str = base.split(":", 1)
    else:
        root_str, qual_str = base, "maj"

    root_pc = NOTE_NAME_TO_PC.get(root_str, 0)
    q = qual_str.lower()
    if q in ("maj", "", "maj6", "6"):
        return root_pc, "maj"
    if q in ("min", "m", "min6"):
        return root_pc, "min"
    if q in ("maj7", "maj9", "maj7(9)"):
        return root_pc, "maj7"
    if q in ("min7", "min9", "minmaj7", "hdim7"):
        return root_pc, "min7"
    if q in ("7", "dom7", "9", "11", "13"):
        return root_pc, "dom7"
    if "sus" in q:
        return root_pc, "sus4"
    if "dim" in q:
        return root_pc, "dim"
    if "aug" in q:
        return root_pc, "aug"
    if "add9" in q or "maj(9)" in q:
        return root_pc, "add9"
    return root_pc, "maj"


def _build_btc_projection_matrix(btc_vocab: List[str]) -> np.ndarray:
    """Build [len(btc_vocab), len(CANDIDATE_CHORDS)] mapping matrix."""
    n_src = len(btc_vocab)
    n_dst = len(CANDIDATE_CHORDS)
    mat = np.zeros((n_src, n_dst), dtype=np.float32)
    cand_index = {pair: idx for idx, pair in enumerate(CANDIDATE_CHORDS)}
    for i, lbl in enumerate(btc_vocab):
        root_pc, qual = _parse_btc_label(lbl)
        if (root_pc, qual) in cand_index:
            mat[i, cand_index[(root_pc, qual)]] = 1.0
        elif qual in ("dim", "add9", "aug"):
            fallback_q: ChordQuality = "min" if qual == "dim" else "maj"
            mat[i, cand_index[(root_pc, fallback_q)]] = 1.0
        else:
            mat[i, n_dst - 1] = 1.0  # N
    return mat


def _format_symbol(root_pc: int, bass_pc: int, quality: ChordQuality) -> str:
    if quality == "N":
        return "N"
    rname = PC_NAMES[root_pc]
    suffix = {
        "maj": "",
        "min": "m",
        "maj7": "maj7",
        "min7": "m7",
        "dom7": "7",
        "sus4": "sus4",
        "dim": "dim",
        "aug": "aug",
        "add9": "add9",
    }[quality]
    sym = f"{rname}{suffix}"
    if bass_pc != root_pc:
        sym = f"{sym}/{PC_NAMES[bass_pc]}"
    return sym


def _key_diatonic_pcs(key_seg: KeySegment) -> set[int]:
    intervals = (0, 2, 4, 5, 7, 9, 11) if key_seg.key_mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    return {(key_seg.key_root_pc + iv) % 12 for iv in intervals}


def extract_bass_and_chords(
    btc_chord_probs: np.ndarray,
    btc_chord_vocab: List[str],
    cqt_bass: np.ndarray,
    chroma_other: np.ndarray,
    stem_rms: np.ndarray,
    frame_times: np.ndarray,
    bars: List[BarInfo],
    key_segments: List[KeySegment],
    melody_lead: List[MelodyNote],
    duration_sec: float,
    switch_penalty: float = 0.55,
) -> Tuple[List[ChordEvent], List[BassNote]]:
    """Extract discrete BassNote events and three-way voted half-bar ChordEvent sequence."""
    if not bars:
        return [], []

    # Build half-bar slots: (bar_idx, half_idx, start_sec, end_sec)
    slots: List[Tuple[int, int, float, float]] = []
    for bar in bars:
        mid = 0.5 * (bar.start + bar.end)
        if mid > bar.start + 0.05:
            slots.append((bar.bar_idx, 0, bar.start, mid))
        if bar.end > mid + 0.05:
            slots.append((bar.bar_idx, 1, mid, bar.end))

    n_slots = len(slots)
    n_cands = len(CANDIDATE_CHORDS)

    # Project BTC probabilities onto our 73-state candidate space
    n_btc = len(btc_chord_probs)
    btc_times = np.linspace(0.0, duration_sec, num=max(1, n_btc), endpoint=False, dtype=np.float32)
    if btc_chord_vocab and len(btc_chord_vocab) == btc_chord_probs.shape[1]:
        proj = _build_btc_projection_matrix(btc_chord_vocab)
        cand_btc_probs = btc_chord_probs @ proj  # [T_c, n_cands]
    else:
        cand_btc_probs = np.full((max(1, n_btc), n_cands), 1.0 / n_cands, dtype=np.float32)

    # Precompute chroma templates for candidate chords [n_cands, 12]
    cand_templates = np.zeros((n_cands, 12), dtype=np.float32)
    cand_pcs_list: List[List[int]] = []
    for idx, (root, q) in enumerate(CANDIDATE_CHORDS):
        pcs = [(root + iv) % 12 for iv in QUALITY_INTERVALS[q]]
        cand_pcs_list.append(pcs)
        for p in pcs:
            cand_templates[idx, p] = 1.0
        norm = float(np.linalg.norm(cand_templates[idx]))
        if norm > 0:
            cand_templates[idx] /= norm

    bass_rms = stem_rms[1]
    bass_thresh = max(1e-4, float(np.percentile(bass_rms, 90)) * 0.12)

    # Per-slot score matrix + discrete bass note extraction
    slot_scores = np.zeros((n_slots, n_cands), dtype=np.float32)
    slot_bass_pc: List[Optional[int]] = [None] * n_slots
    bass_notes: List[BassNote] = []

    for s_idx, (bar_idx, half_idx, st, en) in enumerate(slots):
        f_mask = (frame_times >= st) & (frame_times < en)
        b_mask = (btc_times >= st) & (btc_times < en)

        # Vote 1: BTC probability distribution (log-like scaled posterior)
        if np.any(b_mask):
            btc_vec = cand_btc_probs[b_mask].mean(axis=0)
        else:
            btc_vec = np.full(n_cands, 1.0 / n_cands, dtype=np.float32)
        # Normalize BTC vote to [0, 1]
        btc_max = float(btc_vec.max())
        vote_btc = btc_vec / (btc_max + 1e-6) if btc_max > 0 else btc_vec

        # Acoustic chroma consistency from `other` stem
        if np.any(f_mask):
            ch_vec = chroma_other[:, f_mask].mean(axis=1)
            ch_norm = float(np.linalg.norm(ch_vec))
            vote_chroma = (cand_templates @ (ch_vec / ch_norm)) if ch_norm > 1e-6 else np.zeros(n_cands, dtype=np.float32)
        else:
            vote_chroma = np.zeros(n_cands, dtype=np.float32)

        # Vote 2: Bass CQT root anchor & discrete BassNote extraction
        vote_bass = np.zeros(n_cands, dtype=np.float32)
        if np.any(f_mask) and float(np.mean(bass_rms[f_mask])) >= bass_thresh:
            bass_spec = cqt_bass[:, f_mask].mean(axis=1)  # [36] = MIDI 24..59
            # Slight sub-harmonic weighting: prefer fundamental over upper octave
            weighted = bass_spec.copy()
            weighted[0:24] += 0.35 * bass_spec[12:36]
            best_bin = int(np.argmax(weighted))
            bass_midi = 24 + best_bin
            bass_pc = bass_midi % 12
            bass_conf = float(np.clip(weighted[best_bin] / (float(np.sum(weighted)) * 0.25 + 1e-6), 0.1, 1.0))
            slot_bass_pc[s_idx] = bass_pc
            bass_notes.append(
                BassNote(
                    start=round(st, 4),
                    end=round(en, 4),
                    pitch=int(bass_midi),
                    confidence=round(bass_conf, 4),
                )
            )
            for idx, (root, q) in enumerate(CANDIDATE_CHORDS):
                if q == "N":
                    continue
                if root == bass_pc:
                    vote_bass[idx] = 1.0
                elif bass_pc in cand_pcs_list[idx]:
                    vote_bass[idx] = 0.55  # valid inversion / slash chord

        # Vote 3: Melody strong-beat pitches & active key diatonic prior
        vote_mel = np.zeros(n_cands, dtype=np.float32)
        slot_mel = [m for m in melody_lead if m.start < en and m.end > st]
        if slot_mel:
            mel_pcs = [m.pitch % 12 for m in slot_mel]
            for idx, (root, q) in enumerate(CANDIDATE_CHORDS):
                if q == "N":
                    continue
                chord_set = set(cand_pcs_list[idx])
                hits = sum(1 for pc in mel_pcs if pc in chord_set)
                vote_mel[idx] = float(hits) / float(len(mel_pcs))

        # Active key diatonic prior
        mid_t = 0.5 * (st + en)
        active_key = next((k for k in key_segments if k.start <= mid_t <= k.end), key_segments[0])
        diatonic = _key_diatonic_pcs(active_key)
        vote_key = np.zeros(n_cands, dtype=np.float32)
        for idx, (root, q) in enumerate(CANDIDATE_CHORDS):
            if q == "N":
                vote_key[idx] = -0.35
                continue
            pcs = cand_pcs_list[idx]
            in_key = sum(1 for p in pcs if p in diatonic) / float(len(pcs))
            # Mild preference for core triads when BTC is uncertain
            triad_bonus = 0.08 if q in ("maj", "min") else 0.0
            vote_key[idx] = 0.45 * in_key + triad_bonus

        # Weighted 3-way fusion
        slot_scores[s_idx] = (
            1.40 * vote_btc
            + 0.70 * vote_chroma
            + 1.15 * vote_bass
            + 0.45 * vote_mel
            + vote_key
        )

    # Viterbi temporal smoothing across half-bar slots
    dp = np.zeros((n_slots, n_cands), dtype=np.float32)
    back = np.zeros((n_slots, n_cands), dtype=np.int32)
    dp[0] = slot_scores[0]
    for i in range(1, n_slots):
        prev = dp[i - 1]
        best_global_prev = int(np.argmax(prev))
        best_global_val = float(prev[best_global_prev])
        # Higher inertia within the same bar (half 0 -> half 1) than across barlines
        pen = switch_penalty * (1.25 if slots[i][1] == 1 else 0.85)
        for c in range(n_cands):
            stay_val = float(prev[c])
            switch_val = best_global_val - pen
            if stay_val >= switch_val:
                dp[i, c] = stay_val + slot_scores[i, c]
                back[i, c] = c
            else:
                dp[i, c] = switch_val + slot_scores[i, c]
                back[i, c] = best_global_prev

    chosen = [0] * n_slots
    chosen[-1] = int(np.argmax(dp[-1]))
    for i in range(n_slots - 2, -1, -1):
        chosen[i] = int(back[i + 1, chosen[i + 1]])

    # Build ChordEvent list (with real slash-chord bass_pc when bass is a chord tone)
    chords: List[ChordEvent] = []
    for s_idx, (bar_idx, half_idx, st, en) in enumerate(slots):
        c_idx = chosen[s_idx]
        root_pc, quality = CANDIDATE_CHORDS[c_idx]
        pcs = cand_pcs_list[c_idx]
        b_pc = slot_bass_pc[s_idx]
        # Only emit slash chord if bass_pc is in chord's pitch classes and != root_pc
        eff_bass_pc = b_pc if (b_pc is not None and b_pc in pcs) else root_pc
        if quality == "N":
            eff_bass_pc = 0

        # Confidence from margin over 2nd-best candidate
        row = slot_scores[s_idx]
        top2 = np.partition(row, -2)[-2:]
        margin = float(max(0.0, top2[1] - top2[0]))
        conf = float(np.clip(0.55 + 0.35 * np.tanh(margin), 0.0, 1.0))

        chords.append(
            ChordEvent(
                bar_idx=bar_idx,
                half_idx=half_idx,
                start=round(st, 4),
                end=round(en, 4),
                symbol=_format_symbol(root_pc, eff_bass_pc, quality),
                root_pc=root_pc,
                bass_pc=eff_bass_pc,
                quality=quality,
                pitch_classes=pcs,
                confidence=round(conf, 4),
            )
        )

    # Merge contiguous identical bass_notes for cleaner IR
    merged_bass: List[BassNote] = []
    for bn in bass_notes:
        if merged_bass and merged_bass[-1].pitch == bn.pitch and abs(bn.start - merged_bass[-1].end) < 0.05:
            prev = merged_bass[-1]
            merged_bass[-1] = BassNote(
                start=prev.start,
                end=bn.end,
                pitch=prev.pitch,
                confidence=round(0.5 * (prev.confidence + bn.confidence), 4),
            )
        else:
            merged_bass.append(bn)

    return chords, merged_bass
