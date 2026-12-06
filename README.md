# Antigravity Pop-to-Piano

A modular, zero-hardcoding pop-to-solo-piano arrangement engine:

**MIR Perception (GPU, cached once) -> Symbolic IR (`manifest.json`) -> Constraint-Based Multi-Style Arranger (CPU) -> Salamander Grand Piano Rendering & CI Audit**

## Documentation (Single Source of Truth — v1.2)
- [Requirements Specification (`docs/01_antigravity_pop_to_piano_requirements.md`)](docs/01_antigravity_pop_to_piano_requirements.md)
- [System Architecture & Technical Design (`docs/02_antigravity_pop_to_piano_architecture.md`)](docs/02_antigravity_pop_to_piano_architecture.md)

## Licensing & Third-Party Weight Boundaries
- **Repository source code is 100% MIT Licensed.** This repository does **not** bundle or redistribute any third-party model weights; weights are downloaded at runtime by the user under their respective upstream licenses.
- **Default pre-trained weights notice:** Because publicly available source-separation weights (e.g. Demucs, community RoFormer checkpoints) and vocal MIDI weights (SOME) carry research-only or non-commercial (`CC BY-NC-SA 4.0`) terms, **arrangements generated with the default pre-trained weights are strictly for academic research and personal non-commercial use.**
- Every `manifest.json` and `audit_report.json` automatically records exact backend versions and the effective weight license tier under `provenance`.

## Current Status: Phase 1 — Step 0
- [x] Requirements & Architecture locked at **v1.2** (`docs/`)
- [x] Step 0B: Dual Schema Contracts (`src/features_schema.py` + `src/manifest.py`, Pydantic v2 + JSON Schema) and unit tests (`tests/test_schemas.py`)
- [ ] Step 0A: Run `scripts/env_spike_colab.py` on Colab T4 (Python 3.13) to verify `htdemucs`, `beat_this`, `SOME`, `Basic Pitch (ONNX via onnxruntime)`, and `BTC` end-to-end
- [ ] Step 1–4: Stage 1–4 implementation, `ballad` style arranger, and blind A/B benchmark

## Quick Local Test
```bash
pip install -r requirements.txt
pytest -v
```
