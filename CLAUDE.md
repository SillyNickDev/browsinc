# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

BrowSync is a real-time eyebrow tracking system for VRChat using a hybrid rule-based + ML approach. It estimates VRCFT Unified Expression brow parameters from eye tracking, lower face tracking, and microphone prosody data — enabling expressive brow animation without a Quest Pro headset.

## Two-component system

BrowSync has two independent pieces that work together:

1. **Python server** (`ws_server/`) — runs inference at 90fps, exposes a WebSocket on port 7720
2. **C# VRCFT plugin** (`BrowSyncModule/`) — connects to the server, writes inferred brow shapes into VRCFT so they reach VRChat via OSC

Start the Python server first, then launch VRCFT.

## Commands

### Python server

```bash
# Install dependencies
pip install -r requirements.txt

# Run inference server (rules-only, no TUI)
python -m ws_server.server

# Run inference server with ONNX model and TUI
python -m ws_server.server --model models/browsync.onnx

# Headless mode (no TUI, log to console)
python -m ws_server.server --model models/browsync.onnx --no-tui

# Launch TUI standalone (server embedded inside TUI)
python TUI/tui.py

# Train model
python training/train.py
# Outputs: models/checkpoints/best_model.pt  +  models/browsync.onnx

# Generate synthetic training data (all 52 features including head + prosody)
python data/synthetic/generate_synthetic.py --sessions 60 --frames 2700

# Convert OpenFace 2.0 CSV output to labeled training sessions
python data/synthetic/openface_converter.py --input path/to/output.csv --subject name
```

### Data collection

```bash
# Live recorder — runs instead of the inference server, captures via VRCFT module
python data/record_session.py --subject alice

# Raw OpenXR recorder — reads directly from Quest hardware, bypasses VRCFT
# Requires: Meta Quest Link running, Meta set as active OpenXR runtime, pip install pyopenxr
python data/record_quest_raw.py --subject alice

# Convert existing raw recordings (WebSocket frame log JSONL or feature CSV) to training sessions
python data/convert_raw.py raw_recording.jsonl --subject alice
python data/convert_raw.py path/to/dir/ --subject alice    # batch
```

### C# VRCFT module

```bash
cd BrowSyncModule
dotnet build -c Release
# Post-build step copies DLL to %APPDATA%\VRCFaceTracking\CustomLibs\ automatically
```

No dedicated test runner or lint config is present in this repo.

## Architecture

### Data Flow

```
Input sources (90fps loop):
  VRCFT client         → 14 eye + 13 face features    (WebSocket, push from client)
  MicrophoneProcessor  → 6 prosody features            (background thread, 16kHz audio)
  HeadMotionTracker    → 11 head motion features       (background thread, OpenVR poll)
  Emotion context      → 3 features (optional SER)
  Delta features       → 5 features (computed in-place)
                         = 52 total inputs (schema.py)

Assembly (ws_server/server.py InferenceEngine)
  → RuleBasedEstimator (inference/rules.py)     deterministic baseline → 8 AU values
  → BrowSyncGRU residual (models/gru_model.py)  adds correction in (-1,1) range, scaled 0.4x
  → BrowSmoother (inference/smoother.py)        spring-damper physics per AU
  → 8 VRCFT Unified Expression brow AU outputs  [0, 1]

Output pushed via asyncio queues to all connected WebSocket clients
```

### Inference Modes (automatic fallback)

The server selects the best available mode at runtime. Mode degradation has 300ms hysteresis — a source must be absent for 300ms before the mode drops. Mode transitions blend over 150ms (crossfade of pre-smoother AU targets).

| Mode | Sources |
|------|---------|
| `ml` | eye + face + mic + head + GRU model |
| `rules_only` | eye + face + mic + head, rule base only |
| `mic_head` | mic + head only (no face/eye tracker) |
| `head_only` | head motion only |
| `noise_only` | procedural anti-freeze noise |

VRCFT data expires after 0.5s. `noise_only` is the only mode where brows are zeroed by the C# module rather than forwarded.

### Key Modules

**`data/schema.py`** — Single source of truth for all data shapes. Defines the 52 input features (indices, names, normalization), 8 output AUs, `BrowFrame` dataclass (one timestep), `BrowSequence` (30-frame sliding window = 333ms context), and `NormStats` (z-score params embedded in ONNX metadata). Import feature indices from here — never use raw integers.

**`inference/rules.py`** — `RuleBasedEstimator`: fully deterministic eye/face/prosody/emotion → AU mapping. `RuleWeights` dataclass holds all tunable coupling parameters. Runs every frame even in `ml` mode (GRU predicts residuals on top).

**`models/gru_model.py`** — `BrowSyncGRU`: input projection 52→48, 2-layer GRU (hidden=64), residual head 64→32→8 with Tanh. ~15K parameters, designed for CPU inference. `BrowSyncInference` wraps the model with a rolling 30-frame buffer and combines rule + residual outputs. ONNX export embeds norm_stats and feature names as metadata.

**`ws_server/server.py`** — Core server. `InferenceEngine` runs the 90fps clock in a background thread, assembles frames from all sources, applies hysteresis + crossfade, and pushes outputs to asyncio queues. `ClientSession` tracks per-client VRCFT inputs. Handles control messages: `ping`, `reset`, `recalibrate_head`, `set_mode`, `get_status`, `get_calibration`.

**`inference/microphone.py`** — Background thread; extracts PitchNorm, PitchDelta, EnergyNorm, EnergyDelta, SpeechRate, IsSpeaking via librosa. Per-session prosody normalization using Welford's online algorithm (blends global→session-relative over 300 frames). Optional `MicrophoneProcessorWithSER` integrates SpeechBrain for emotion context.

**`inference/head_motion.py`** — Background thread using **OpenVR** (`VRApplication_Background` mode, not OpenXR). Uses OpenVR instead of OpenXR because SteamVR's OpenXR runtime requires a graphics context even for headless pose queries; OpenVR bypasses this. Calibrates neutral pose from first 2.5s average. Outputs pitch/roll/yaw, Y/Z translation, velocity and acceleration, normalised to [-1,1].

**`inference/smoother.py`** — Per-AU second-order spring-damper with asymmetric attack/decay (raises fast, lowers slow). Parameters are configurable via `config.json` (see Design Constraints).

**`training/train.py`** — `BrowSequenceDataset` precomputes rule estimates for every sequence at construction time and caches them — this avoids rerunning the rule estimator per-sample at training time. Batch size 256, `num_workers=0` (faster on Windows). `BrowSyncLoss` = MSE + temporal smoothness penalty + asymmetric per-output weights (raises 1.3x). Unlabelled frames contribute at 0.25 weight. Config: 60 epochs, LR=3e-4, early stop patience=15.

**`TUI/tui.py`** — Textual app embedding the server as an asyncio worker. `InferencePanel` shows mode (color-coded), FPS, per-AU bar meters, source status, and calibration phase. Keys: `q`=quit, `r`=recalibrate head, `d`=donate session to HF Hub, `Ctrl+L`=dev log.

**`BrowSyncModule/BrowSyncModule.cs`** — C# VRCFT plugin (net7.0). Sends current VRCFT eye/face data to the Python server as `frame` messages and writes received brow AUs into `UnifiedTracking.Data.Shapes`. Zeros brows in `noise_only` mode. Uses a capacity-1 `Channel<string>` (DropOldest) for the send queue. VRCFT enum name mismatches: `EyeClosedLeft/Right` → derived from `1 - Openness`; `LipCornerPull` → `MouthCornerPull`; `LipCornerDepressor` → `MouthFrown`; `CheekRaiser` → `CheekSquint`; `LipStretch` → `MouthStretch`.

**`data/record_quest_raw.py`** — Records raw `XR_FB_face_tracking2` face expression weights directly from the Quest via Meta's OpenXR runtime, bypassing VRCFT entirely. Quest Pro sessions are saved with `has_labels=True` (brow AUs are hardware ground truth). Requires `pyopenxr` and Meta's runtime set as the active OpenXR runtime.

### Data Formats

**Session files** (`data/sessions/{train,val,donated}/`, `.jsonl`): one `BrowFrame` JSON per line.
```json
{"timestamp_ms": 123.4, "inputs": [52 floats], "targets": [8 floats], "has_labels": true, "session_id": "uuid"}
```
Sessions without Quest Pro ground truth have `has_labels: false`; targets are filled by `RuleBasedEstimator` during dataset loading.

**WebSocket protocol**:
- Client → Server: `{"type": "frame", "ts": <ms>, "inputs": {<feature_name>: <value>, ...}}`
- Server → Client: `{"type": "brow", "ts": <ms>, "outputs": {<au_name>: <value>, ...}, "mode": "ml", "head_tracking": true, "mic_active": true}`

**Control messages** (client → server):

| Message | Description |
|---------|-------------|
| `{"type": "ping"}` | Keepalive → `pong` |
| `{"type": "reset"}` | Clear GRU buffer + recalibrate head |
| `{"type": "recalibrate_head"}` | Restart head neutral pose calibration |
| `{"type": "set_mode", "mode": "..."}` | Force inference mode |
| `{"type": "get_status"}` | Server status + calibration phase |
| `{"type": "get_calibration"}` | Calibration phase + per-AU output variance (last 3s) |

### Design Constraints

- All inputs are z-score normalised using stats embedded in the ONNX file — do not change input scaling without retraining and re-exporting.
- The GRU residual is scaled by 0.4 before adding to the rule estimate; changing this affects how aggressively the model overrides the rule base.
- Sequence length is fixed at 30 frames (`SEQUENCE_LENGTH` in `schema.py`); changing it requires retraining.
- The ONNX model at `models/browsync.onnx` is self-contained (weights in `.data` sidecar); both files must stay together.
- `data/sessions/donated/` is gitignored — it holds opt-in Quest Pro user data for fine-tuning.
- Smoother parameters (attack/decay hz, stiffness) are configurable per AU via `config.json` in the project root. The server loads it at startup; if absent, compiled defaults are used. Schema: `{"smoother": {"BrowInnerUpLeft": {"attack_hz": 8.0, "decay_hz": 3.0, "stiffness": 80.0, "damping": 0.9}, ...}}`.
- Head motion features live in `[-1, 1]`, not `[0, 1]` — clip/clamp accordingly when generating or processing data.
- `data/sessions/donated/` is gitignored. `pyopenxr` is an optional dependency (only needed for `record_quest_raw.py`).
