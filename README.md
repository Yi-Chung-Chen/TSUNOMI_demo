# sygard-motion

> **Release Repository**: The clean TSUNOMI / ONR delivery snapshot (with bundled pretrained assets and example scene) is maintained at [inouye-lab/sygard-motion](https://github.com/inouye-lab/sygard-motion). This repository retains the full development history.

Online airspace anomaly detection, autoregressive multi-agent trajectory forecasting, and pre-entry threat inference for Chicago O'Hare International Airport (KORD), developed under the TSUNOMI program.

## Overview

`sygard-motion` processes causal 3 Hz multi-object airspace tracks (commercial ADS-B traffic and detected UAVs) to:

1. **Detect anomalous behavior (`src/eval/anomaly_state.py`, `src/integrated/scoring.py`)**: A non-neural 3D location-conditioned state density (250 m spatial grid conditioned on altitude, speed, and heading, with spatial pooling and smoothing) fitted purely on normal O'Hare ADS-B traffic — requiring zero UAV training labels.
2. **Forecast 30 s multi-modal trajectories (`src/model/air_smart.py`)**: A SMART-style autoregressive motion-token Transformer with optional runway-anchor cross-attention, using a discrete `K = 2048` 2 s motion vocabulary (`assets/`). Given 6 s of causal observed history, it samples 32 joint 30 s futures every 2 s and clusters them into up to 4 representative modes weighted by sample share.
3. **Infer intent and escalate threat (`src/integrated/scenario_status.py`)**: Evaluates predicted 3D entry into a runtime-configurable 3D protected zone (`Normal` -> `Unusual activity` -> `Potential intrusion` at >= 8/32 predicted entries -> persistent `High threat` latch upon confirmed entry).

### Key Results

- **Mixed-traffic anomaly detection** (100 O'Hare scenarios, 120 UAVs + commercial flights, 1 m simulated tracker noise): **100% UAV detection** (`2.0 s` median first-flag lag, `0` missed) at **3.4%** commercial aircraft flag rate (`1.2–1.7%` on runway-crossing scenarios).
- **Held-out 30 s trajectory forecasting** (O'Hare `2026-10-04`, 32 rollouts, runway-anchor model): horizontal `minADE = 25.3 m` vs. `131.2 m` constant-velocity (CV) baseline; vertical `minADE = 5.3 m` vs. `49.3 m` CV; 30 s horizontal miss rate `2.8%` vs. `21.8%` CV.
- **Pre-entry warning lead time**: `15.3 s` (shortest-path runway crossing) and `38.7 s` (detection-avoidance "worst-case" runway crossing) ahead of terminal protected-zone entry.

## Repository Layout

```text
sygard-motion/
  assets/                 # Committed K=2048 discrete 2 s motion dictionary (.pkl)
  configs/                # Hydra training/data/model configs & integrated demo configs
  demo_example/           # Rendered MP4 demo clips (runway-crossing & mixed O'Hare scenes)
  docs/                   # Evaluation reports, motion dictionary figures, and output index
  install/                # Python dependency list (requirements.txt)
  scripts/                # CLI runners for preprocessing, training, evaluation, and rendering
  src/
    common/               # SMART attention/embedding layers, geometry, unit conversions
    preprocess/           # JSONL ingestion, date splits, windowing, K-disk motion dictionary
    data/                 # PyTorch / PyG datasets, datamodule, target builder
    tokens/               # Motion tokenizer
    model/                # AirSmart autoregressive Transformer & runway-anchor decoder
    metrics/              # Token cross-entropy & accuracy metrics
    rollout/              # Joint autoregressive sampling and rollout I/O
    eval/                 # Trajectory metrics (ADE/FDE/minADE/miss rate), anomaly density, GIFs
    integrated/           # Online causal scoring, threat escalation, and Airspace Monitor renderer
  tests/                  # 140 unit & integration tests
  LICENSE, LICENSE.SMART  # Project and upstream SMART/NVIDIA licenses
```

## Installation & Dependencies

Tested with **Python 3.11.9** on Linux (`PyTorch 2.4.1+cu121`, `Lightning 2.4.0`, `torch-geometric 2.7.0`, `hydra-core 1.3.2`).

```bash
conda create -n sygard-motion python=3.11 -y
conda activate sygard-motion
pip install -r install/requirements.txt
```

- **Optional system dependency**: `ffmpeg` is required only if exporting rendered MP4 videos.
- Note: `scripts/catk.sh` and `scripts/test.sh` are thin convenience wrappers around a local `catk` conda environment; on any other machine, invoke `python` and `pytest` directly from your activated environment.

## Data & Hardware Requirements

- **Included in this repository**:
  - Pre-built `K = 2048` motion dictionary (`assets/`).
  - Rendered sample demo videos (`demo_example/`).
  - Complete unit/integration test suite (`tests/`), which runs without any external dataset.
- **External data required for full training or dataset-wide evaluation**:
  - `SYGARD-Dataset` O'Hare 3 Hz ADS-B JSONL scenarios (`ord_aircraft_training_800_3hz`, `ord_mixed_100_3hz`, and/or `ord_runway_crossing_intent_10m`).
  - Point `configs/paths/default.yaml` (or Hydra override `paths.raw_data_dir=...`) to the external dataset directory. Processed files and outputs are written to git-ignored `data/` and `outputs/`.
- **Hardware**:
  - **CPU**: Sufficient for all unit tests, anomaly scoring (`< 1 ms` per 3 Hz step), and online inference/rendering (`~0.56 s` per 32-sample 30 s rollout on CPU vs. a `2.0 s` update cadence).
  - **GPU**: Recommended for training `AirSmart` (single NVIDIA CUDA GPU with >= 16 GB VRAM; 20 epochs with batch size 32).

## Configuration

- **Training & model configs** (`configs/`): Managed with [Hydra](https://hydra.cc/). Key files:
  - `configs/run.yaml` — main entry point.
  - `configs/data/sygard.yaml` — 3 Hz timing (`6 s` history, `2 s` tokens, `30 s` horizon).
  - `configs/model/air_smart.yaml` — Transformer decoder architecture and optional `runway_anchors` flag.
  - `configs/experiment/air_pre_bc.yaml` — behavior-cloning training schedule (`20` epochs, `seed=817`).
- **Online demo configs** (`configs/integrated_demo/`):
  - `configs/integrated_demo/v2_anchor.json` — checkpoint path, 3D protected zone polygon & altitude range (`0–180 m` AGL), and simulated tracker noise settings.

## Quick Verification

To verify the installation and core pipeline (no external dataset or GPU required):

```bash
pytest tests/ -q
```

Expected output: `140 passed` (covers coordinate geometry, motion-token quantization, 3D state-density scoring, `AirSmart` model forward pass, rollout sampling, and online threat-escalation/latch logic).

To inspect Hydra CLI configuration:

```bash
python -m src.run --help
```

## Example Workflows

### 1. Data Ingestion, Splits, and Motion Dictionary
```bash
python -m src.preprocess.ingest --raw-dir /path/to/ord_aircraft_training_800_3hz --out-dir data/processed
python -m src.preprocess.split --processed-dir data/processed --out-dir data/splits
python -m src.preprocess.windows --processed-dir data/processed --splits-dir data/splits
```

### 2. Fit 3D Location-Conditioned State Density (Anomaly Detector)
```bash
python -m src.eval.anomaly_state
# Or fit balanced 13-day density and evaluate mixed O'Hare scenarios:
python -m scripts.m13_fit_and_eval --mixed-dir /path/to/ord_mixed_100_3hz
```

### 3. Train Autoregressive Trajectory Forecaster (GPU Recommended)
```bash
python -m src.run experiment=air_pre_bc model.runway_anchors=true
```

### 4. Evaluate Rollouts and Render Online Airspace Monitor Demos (CPU)
```bash
# Held-out 32-rollout trajectory evaluation (ADE / FDE / minADE / miss rate vs. CV):
python -m scripts.run_demo

# Full online anomaly + 30 s forecast + threat demo MP4 for a mixed O'Hare scenario:
python -m scripts.render_unreal_full_scene scenario_000077 \
  --scorer-dir outputs/anomaly_state_v2a \
  --out-root outputs/demo_renders
```

## Sample Demos & Documentation

- **Rendered Demo Clips**: [`demo_example/`](demo_example/) (`ord_runway_crossing_shortest.mp4`, `ord_runway_crossing_worst_case.mp4`, `scenario_000077_t90_150s.mp4`, `scenario_000006_t96_156s.mp4`).
- **Trajectory Forecasting & Runway-Anchor Evaluation**: [`docs/runway_anchor_results.md`](docs/runway_anchor_results.md), [`docs/runway_anchor_method.md`](docs/runway_anchor_method.md).
- **Motion Dictionary Reconstruction**: [`docs/motion_dict.md`](docs/motion_dict.md), [`docs/motion_dict_fan.png`](docs/motion_dict_fan.png).
- **Output Directory Index**: [`docs/outputs_index.md`](docs/outputs_index.md).

## Licenses & Provenance

- Copied SMART / CAT-K model and utility layers retain their original NVIDIA / SMART headers; see [`LICENSE`](LICENSE) and [`LICENSE.SMART`](LICENSE.SMART).
- Aircraft traffic traces are derived from ADSB.lol historical data (ODbL 1.0), via `SYGARD-Dataset`.
