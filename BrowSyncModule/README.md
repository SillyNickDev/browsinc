# BrowSyncModule — VRCFT Plugin (C#)

The VRCFT integration layer for BrowSync. Connects to the BrowSync Python inference server over WebSocket, sends current VRCFT eye and face expression data each frame, receives inferred brow AU values, and writes them to `UnifiedTracking.Data.Shapes` so VRCFT can forward them to VRChat via OSC.

All inference logic lives in Python. This plugin is intentionally a thin pipe — it does no ML, no signal processing, and no rule evaluation.

---

## How it fits in

```
BrowSync Python server  ◄──frame msg──  BrowSyncModule (VRCFT plugin)  ◄──  VRCFT tracker
  (inference at ~90fps)  ──brow msg──►  (writes 8 brow shapes)          ──OSC──►  VRChat
                          ws://localhost:7720
```

The module sends current VRCFT eye/face data to the Python server as `frame` messages each update, and receives inferred brow AUs in return. The VRCFT module list shows live server status (mode, model, head, mic, calibration).

---

## Prerequisites

- [VRCFaceTracking v5+](https://github.com/benaclejames/VRCFaceTracking)
- .NET 7 SDK
- BrowSync Python server (`python -m ws_server.server` from the repo root)

---

## Build

```bash
cd BrowSyncModule
dotnet build -c Release
```

The post-build step copies `BrowSyncModule.dll` to `%APPDATA%\VRCFaceTracking\CustomLibs\` automatically.

---

## Usage

1. Start the BrowSync Python server:
   ```bash
   python -m ws_server.server --model models/browsync.onnx
   ```
2. Launch VRCFaceTracking — BrowSyncModule appears in the module list automatically.
3. Launch VRChat.

The module connects in the background. If the server isn't running yet, it retries automatically with no blocking during VRCFT startup.

---

## Configuration

Add a `client` section to `config.json` (repo root, `%APPDATA%\BrowSync\config.json`, or `%APPDATA%\VRCFaceTracking\config.json`):

```json
{
  "client": {
    "host": "localhost",
    "port": 7720,
    "max_send_fps": 90
  }
}
```

| Setting | Default | Description |
|---------|---------|-------------|
| `host` | `localhost` | Python server hostname |
| `port` | `7720` | WebSocket port |
| `max_send_fps` | `90` | Outbound frame rate cap (30–120) |

---

## Connection behaviour

| Event | Behaviour |
|-------|-----------|
| Module initialises | Non-blocking — WS thread connects in background |
| Server not yet running | Exponential backoff 1s → 15s; module name shows `disconnected` |
| Server disconnects | Brows fade to neutral over 200ms; reconnects in background |
| Server stops sending (socket still open) | Output goes stale after 400ms and brows fade out |
| Reconnected | Sends `recalibrate` + polls `get_status` / `get_calibration` |
| Server in `noise_only` mode | Brows fade to neutral — procedural noise is not forwarded |
| Idle | `ping` every 5s; status/calibration poll every 10s |

The staleness timeout matters: without it, a server whose inference thread stalled
while the WebSocket stayed open would leave the last received values applied
indefinitely, freezing the avatar's brows mid-expression with no visible error.

---

## Unified Expressions — brow output reference

Verified by reflection against the bundled `VRCFaceTracking.Core.dll`
(**v5.4.5.0**), not copied from documentation. The enum has 89 members; the
eight brow shapes occupy indices 4–11:

| Index | `UnifiedExpressions` member | Meaning |
|------:|---|---|
| 4 | `BrowPinchRight` | Right eyebrow pinches inward |
| 5 | `BrowPinchLeft` | Left eyebrow pinches inward |
| 6 | `BrowLowererRight` | Outer right eyebrow pulls down |
| 7 | `BrowLowererLeft` | Outer left eyebrow pulls down |
| 8 | `BrowInnerUpRight` | Inner right eyebrow pulls up |
| 9 | `BrowInnerUpLeft` | Inner left eyebrow pulls up |
| 10 | `BrowOuterUpRight` | Outer right eyebrow pulls up |
| 11 | `BrowOuterUpLeft` | Outer left eyebrow pulls up |

These are the **base (anatomical) shapes**. Modules write them into
`UnifiedTracking.Data.Shapes[index].Weight` as floats in `[0, 1]`.
`UnifiedTracking.Data.Shapes` is a *field* holding a `UnifiedExpressionShape[]`,
and `UnifiedExpressionShape` is a **struct with a single `Weight` field**, so
indexing the array and assigning `.Weight` mutates in place correctly.

### Avatar-facing parameters are derived, not written directly

An avatar rarely uses the eight base shapes. VRCFT derives the combined
"Simple Expressions" from them, so writing the base shapes is sufficient and
writing the combined ones is not possible:

| Simple expression | Blend |
|---|---|
| `BrowUpRight` | `BrowOuterUpRight` × 0.6 + `BrowInnerUpRight` × 0.4 |
| `BrowUpLeft` | `BrowOuterUpLeft` × 0.6 + `BrowInnerUpLeft` × 0.4 |
| `BrowDownRight` | `BrowLowererRight` × 0.75 + `BrowPinchRight` × 0.25 |
| `BrowDownLeft` | `BrowLowererLeft` × 0.75 + `BrowPinchLeft` × 0.25 |

Further combinations (`BrowUp`, `BrowDown`, `BrowInnerUp`, `BrowExpression`)
average the corresponding left/right pairs.

**Consequence for tuning:** an avatar driven by `BrowDown*` responds to
`BrowLowerer` three times as strongly as to `BrowPinch`. BrowSync's rule base
produces very little `BrowPinch`, so on a `BrowDown`-only avatar the pinch
outputs are nearly invisible by design.

### If the avatar does not move

1. Confirm the avatar actually has brow parameters — VRCFT only sends
   parameters the avatar declares. `BrowUp`/`BrowDown` are the common ones.
2. Check the VRCFT log for `[BrowSync] Module state -> ...`. The module logs
   every state transition and logs what VRCFT offered at `Initialize`.
3. Confirm only **one** copy of the module is installed. See *Installation*.

---

## Installation layout

VRCFT 5.x discovers modules as:

```
%APPDATA%\VRCFaceTracking\CustomLibs\<ModuleId>\
    BrowSyncModule.dll
    module.json
```

`module.json` carries `ModuleId`, `DllFileName` and `ModuleName`; the folder
name must equal `ModuleId`. `dotnet build -c Release` deploys this automatically
and removes any stale loose `BrowSyncModule.dll` left at the `CustomLibs` root
by older builds — two copies would mean two WebSocket clients fighting over the
same eight shapes.

### Coexisting with other modules

VRCFT grants each capability to the **first** module that claims it
(`expressionAvailable = ExpressionStatus == ModuleState.Uninitialized`), and
runs every module's `Update()` on its own thread.

With a lower-face module such as Project Babble loaded, BrowSync sees
`expressionAvailable == false`. It claims expression anyway, deliberately:
BrowSync writes **only** the eight brow shapes, and neither Babble (mouth /
lower face) nor ETVR (eyes) produces brow data, so there is no contention.

`Update()` is intentionally **not** gated on `Status == ModuleState.Active`.
VRCFT keeps calling `Update()` even for a module it has marked `Idle`, so that
gate meant BrowSync silently wrote nothing on any setup where another module
owned expression — while its WebSocket stayed connected and the server kept
streaming brow values, which looks exactly like "the model works but the avatar
never moves".

---

## Derived inputs

Three of the 27 features the module sends are not read directly off a VRCFT shape:

| Feature | Derivation | Why |
|---|---|---|
| `BlinkLeft` / `BlinkRight` | Lid closure vs. a slowly-adapting per-user open baseline | The schema defines these as a blink *event* (~0 at rest, →1 during closure), which is how the training data is generated. Sending `1 - Openness` reported a constant blink of 0.2–0.45 depending on headset fit, permanently damping the brow raise through the rule estimator's `blink_suppress_raise` term. |
| `MouthOpen` | `JawOpen * (1 - MouthClosed)` | Actual lip aperture — the jaw can be open with lips sealed. This previously passed `JawOpen` verbatim, making `MouthOpen` a duplicate that carried no independent information. |
| `EyeLidTightenerLeft` / `Right` | Always `0` | Unified Expressions has no distinct lid-tightener shape. Intentionally left zero because no synthetic expression state sets it either, so the feature is consistently zero on both sides of the pipeline. Deriving a value here without also generating it in `generate_synthetic.py` would create a train/serve mismatch. |

---

## Performance notes

- `Update()` never sleeps — VRCFT drives cadence; no artificial 11ms throttle
- Frame JSON built with a **cached** `Utf8JsonWriter` + `ArrayBufferWriter` per thread, into a pooled buffer. Both writers used to be allocated fresh on every frame (~90/s)
- Inbound messages are parsed straight from UTF-8 bytes, avoiding the two string allocations per message the previous `StringBuilder` path required
- Send loop uses async channel wait (no 2ms polling)
- Brow outputs stored as a struct snapshot with lock — minimal GC pressure on the hot path
- Module status text is only written when it changes, rather than reassigned every 500ms

---

## Build notes

The module targets **net7.0 because VRCFT's assemblies do** — it is loaded into the
VRCFaceTracking process and must match its runtime. Do not raise the TFM without
upgrading VRCFT itself.

`Microsoft.Extensions.Logging.Abstractions` is pinned to the version
`VRCFaceTracking.Core.dll` binds against (10.0.x), deliberately newer than the
target framework, with `ExcludeAssets=runtime` so no conflicting copy ships
alongside the module. The single remaining `MSB3277` build warning
(`System.Text.Json` 7.0 vs 10.0) is expected and documented in the `.csproj`.

VRCFT assemblies resolve from `libs/` first, falling back to an installed VRCFT.

---

## Shapes written

Only these eight `UnifiedExpressions` values are touched:

| UnifiedExpression | Description |
|-------------------|-------------|
| `BrowInnerUpLeft` | Inner brow raise, left |
| `BrowInnerUpRight` | Inner brow raise, right |
| `BrowOuterUpLeft` | Outer brow raise, left |
| `BrowOuterUpRight` | Outer brow raise, right |
| `BrowLowererLeft` | Brow furrow / lower, left |
| `BrowLowererRight` | Brow furrow / lower, right |
| `BrowPinchLeft` | Inner brow scrunch, left |
| `BrowPinchRight` | Inner brow scrunch, right |
