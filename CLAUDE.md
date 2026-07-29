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

**Preferred: record from inside the TUI.** `Ctrl+R` toggles recording while the
inference server keeps running, so brows keep working on the avatar while data
is captured. The recorded vector is the exact one inference consumed. Sessions
land in `data/sessions/donated/`; `D` shares them (after consent), `Shift+D`
opens the sharing settings.

```bash
# Standalone recorder — runs INSTEAD of the inference server
python data/record_session.py --subject alice

# Raw OpenXR recorder — reads directly from Quest hardware, bypasses VRCFT
# Requires: Meta Quest Link running, Meta set as active OpenXR runtime, pip install pyopenxr
python data/record_quest_raw.py --subject alice

# Convert existing raw recordings (WebSocket frame log JSONL or feature CSV) to training sessions
python data/convert_raw.py raw_recording.jsonl --subject alice
python data/convert_raw.py path/to/dir/ --subject alice    # batch
```

### Donation ingest Space

```bash
# Run the ingest endpoint locally. DRY_RUN validates uploads without storing
# them, so a deployment can be verified before the write token is attached.
cd ingest_space && pip install -r requirements.txt
DRY_RUN=1 RATE_MAX=500 uvicorn app:app --port 7901
curl localhost:7901/health

# Guard against the Space's duplicated schema constants drifting from schema.py
python tests/test_ingest_schema_sync.py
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

**`training/train.py`** — `BrowSequenceDataset` stores each session once as a contiguous normalised array and slices windows on demand (materialising every window duplicated each frame 30x). Each item is a `SEQUENCE_LENGTH + 1` block yielding two temporally consecutive windows. Batch size 256, `num_workers=0` (faster on Windows). `BrowSyncLoss` = MSE + temporal smoothness across those consecutive predictions + residual L2 anchor + asymmetric per-output weights (raises 1.3x). Sample weight comes from `label_source`. Weights are EMA-averaged (with warmup) and the EMA copy is what gets validated and exported. Config: 60 epochs, LR=3e-4, early stop patience=15.

Training reports validation MAE for the model *and* for the rule baseline on real-labelled frames only. **If the model does not beat the baseline, it should not be served** — the run prints a warning when that happens. `--residual-anchor` raises or lowers the L2 penalty on the residual: higher keeps the model closer to the deterministic baseline and more stable on unfamiliar input.

**`data/session_writer.py`** — `SessionWriter`: the one place a recording becomes a `.jsonl`. Used by both the standalone recorder and the in-server tee, so there is a single definition of a recorded frame. Flushes every 90 frames; a crash costs ~1s, not the session.

**`inference/consent.py`** — `ConsentState` and the disclosure text. `allows_upload` is the single gate every upload path must consult; it requires an explicit grant **and** a matching `CONSENT_VERSION`. Defaults to opt-out and fails closed on unreadable config. Bump `CONSENT_VERSION` whenever what is collected changes — old consent then stops counting until the user is asked again.

**`inference/donation.py`** — `DonationClient`: gzip + POST to the ingest endpoint, bounded retry, no retry on 4xx. Failed uploads stay on disk and retry next launch; successful ones are renamed to `*.uploaded.jsonl` so they are never re-sent. Uploads no token and no free-text — subject tags stay in the local filename only, never in `session_id`.

**`ingest_space/app.py`** — Public FastAPI endpoint deployed as an HF Space. Holds the dataset write token server-side so contributors never need one. Validates every frame (exact lengths, finite, per-feature range) before anything is committed; one bad frame rejects the session. Rate limited per IP. **Duplicates `NUM_INPUTS`/`NUM_BROW_OUTPUTS`/signed-feature indices from `schema.py`** because it deploys independently — `tests/test_ingest_schema_sync.py` guards the drift.

**`TUI/tui.py`** — Textual app embedding the server as an asyncio worker. `InferencePanel` shows mode (color-coded), FPS, per-AU bar meters, source status, and calibration phase. Keys: `q`=quit, `r`=recalibrate head, `m`=recalibrate mic, `g`=reset GRU, `Shift+R`=recalibrate all, `Ctrl+R`=**toggle recording**, `d`=share recordings, `Shift+D`=sharing settings, `Ctrl+L`=dev log. The record indicator sits top-right: dim `○ Record` when idle, blinking `● Recording mm:ss · N frames` when active.

**`BrowSyncModule/BrowSyncModule.cs`** — C# VRCFT plugin (net7.0). Sends current VRCFT eye/face data to the Python server as `frame` messages and writes received brow AUs into `UnifiedTracking.Data.Shapes`. Zeros brows in `noise_only` mode. Uses a capacity-1 `Channel<string>` (DropOldest) for the send queue. VRCFT enum name mismatches: `EyeClosedLeft/Right` → derived from `1 - Openness`; `LipCornerPull` → `MouthCornerPull`; `LipCornerDepressor` → `MouthFrown`; `CheekRaiser` → `CheekSquint`; `LipStretch` → `MouthStretch`.

**`data/record_quest_raw.py`** — Records raw `XR_FB_face_tracking2` face expression weights directly from the Quest via Meta's OpenXR runtime, bypassing VRCFT entirely. Quest Pro sessions are saved with `has_labels=True` (brow AUs are hardware ground truth). Requires `pyopenxr` and Meta's runtime set as the active OpenXR runtime.

### Data Formats

**Session files** (`data/sessions/{train,val,donated}/`, `.jsonl`): one `BrowFrame` JSON per line.
```json
{"timestamp_ms": 123.4, "inputs": [52 floats], "targets": [8 floats], "has_labels": true, "session_id": "uuid", "label_source": "quest_pro"}
```
Sessions without ground truth have `has_labels: false`; targets are filled by `RuleBasedEstimator` during dataset loading.

`label_source` records where `targets` came from and sets the training loss weight (`LABEL_SOURCE_WEIGHTS` in `schema.py`). It is optional in the file and back-filled from `has_labels` when absent.

| label_source | weight | meaning |
|---|---|---|
| `quest_pro` | 1.00 | hardware ground truth |
| `openface`  | 0.70 | OpenFace vision-model AU estimates |
| `synthetic` | 0.50 | procedural ground truth from the synthetic generator |
| `rule`      | 0.05 | pseudo-label from `RuleBasedEstimator` |

**Rule-labelled frames must never be weighted like real data.** Their `targets` equal the rule baseline by construction, so the loss they induce is minimised by a residual of exactly zero — training on them at full weight teaches the model to predict nothing. The 0.05 weight keeps them as a deliberate "stay near the baseline" anchor.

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
- The GRU residual is scaled before being added to the rule estimate (default 0.4; `DEFAULT_RESIDUAL_SCALE` in `gru_model.py`). The value is written into the ONNX metadata at export and read back by the server — never hardcode it at the call site.
- **The rule baseline is `RuleBasedEstimator.estimate_baseline()`, which is `estimate()` plus `apply_head_motion_rules()`.** Training and serving must both go through it. They used to diverge — head motion contributes up to ~1.0 to the inner brow and was only applied at inference — so residuals were learned against one baseline and applied to another.
- Use `RuleBasedEstimator(deterministic=True)` for any offline labelling or baseline computation. The default estimator adds time-accumulating procedural noise, so two calls on the same frame disagree; with noise on, `target - baseline` becomes unlearnable jitter.
- Synthetic ground truth is generated independently of `RuleBasedEstimator` (per-state brow poses in `generate_synthetic.py`). It must stay that way — labelling synthetic data with the rule estimator makes the residual objective degenerate.
- Synthetic input features must match live distributions: prosody at 10 Hz held between updates, `PitchDelta`/`EnergyDelta` as `(newest - oldest) * 3.0` over a 10-sample history, binary `IsSpeaking`. See the generator docstring.
- Sequence length is fixed at 30 frames (`SEQUENCE_LENGTH` in `schema.py`); changing it requires retraining.
- The ONNX model at `models/browsync.onnx` is self-contained (weights in `.data` sidecar); both files must stay together.
- **The model is not in the repo.** `models/*.onnx*` is gitignored; models ship as GitHub Release assets (`browsync-model.zip`) built by `.github/workflows/release.yml`. A fresh clone has no model and correctly falls back to `rules_only`. Do not commit one — it is large, binary, and changes every training run.
- The version lives in `browsync_version.py`. The csproj and `module.json` carry their own copies because MSBuild cannot import Python; `.github/workflows/ci.yml` fails the build if the three disagree.
- Releases are tagged by codename (`Lively-Lodjur`, `Nimble-Näbbdjur`, `Observant-Orm`) — alliterative adjective + Swedish animal, Ubuntu-style, advancing one letter each time. The release workflow parses the version and notes straight out of `CHANGELOG.md`, so the heading format `## v0.3.0 — *Observant Orm*` must be kept exactly.
- `data/sessions/donated/` is gitignored — it holds opt-in Quest Pro user data for fine-tuning.
- Smoother parameters are configurable per AU via `config.json` in the project root. The server loads it at startup; if absent, compiled defaults are used. Schema: `{"smoother": {"BrowInnerUpLeft": {"attack_hz": 8.0, "decay_hz": 3.0, "damping": 0.9}, ...}}`. `attack_hz`/`decay_hz` are true natural frequencies (spring constant is `(2*pi*f)^2`). The old `stiffness` key is accepted and ignored — it used to be the only parameter with any effect, because `omega` was computed from the frequencies and then never used.
- Head motion features live in `[-1, 1]`, not `[0, 1]` — clip/clamp accordingly when generating or processing data.
- `data/sessions/donated/` is gitignored. `pyopenxr` is an optional dependency (only needed for `record_quest_raw.py`).
- **Nothing may upload without `ConsentState.load().allows_upload`.** Check it immediately before the network call, not only in the UI — the UI is not the security boundary. Consent defaults to off, is versioned, and fails closed.
- **No credential belongs on a contributor's machine.** The dataset write token lives only as a Space secret. If a change would require shipping a token, the design is wrong.
- Anything uploaded is public and permanent. Keep the payload to schema features — never subject names, filenames, or free text. `--subject` is a local filename tag and must not reach `session_id`.
- `MicrophoneProcessor` and `HeadMotionTracker` expose `.latest` (→ `to_feature_dict()` / `to_array()`). There is no `get_features()`; calling it raised `AttributeError` on every frame and silently broke both recorders for a long time.
