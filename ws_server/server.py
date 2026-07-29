"""
BrowSync — WebSocket inference server (push-mode with fallback).

Output modes (automatic, based on available data sources):
  ml          — eye + face + mic + head + GRU model  (full pipeline)
  rules_only  — eye + face + mic + head, rule base only
  mic_head    — no face/eye tracker; mic + head motion only
  head_only   — no face/eye, no mic; head motion only
  noise_only  — nothing available; procedural noise only

The server runs its own 90fps clock and pushes output continuously.
VRCFT client frames are merged in when available — they don't drive
the clock. This means the preview works even with no face tracker,
and mic/head data is always used regardless of VRCFT status.

WebSocket protocol unchanged — see previous server.py for full docs.
New control messages:
  { "type": "recalibrate_head" }   — restart head motion calibration
  { "type": "get_status" }         — returns current status JSON
  { "type": "get_calibration" }    — returns calibration phase + per-AU variance

Port: 7720
"""

import atexit
import asyncio
import json
import logging
import os
import re
import time
import threading
import uuid
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import websockets

from data.schema import (
    BrowFrame, NormStats, NUM_INPUTS, INPUT_INDEX, BROW_OUTPUTS,
    HEAD_MOTION_FEATURES, PROSODY_FEATURES, SEQUENCE_LENGTH,
    LABEL_SOURCE_QUEST_PRO,
)
from data.session_writer import SessionWriter
from inference.rules import RuleBasedEstimator, apply_head_motion_rules
from inference.smoother import BrowSmoother
from inference.head_motion import HeadMotionTracker
from inference.microphone import MicrophoneProcessor, MicrophoneProcessorWithSER
from inference.preview import PreviewStatus
from models.gru_model import BrowSyncGRU, BrowSyncInference, load_from_onnx_metadata


class _NullPreview:
    """No-op preview for --no-tui / headless mode (no Textual dependency)."""
    def start(self) -> None: pass
    def stop(self)  -> None: pass
    def update(self, _status) -> None: pass


def _make_mic_processor() -> MicrophoneProcessor:
    """Use SpeechBrain-enhanced processor if speechbrain is installed."""
    try:
        import speechbrain  # noqa: F401
        log.info("SpeechBrain detected — using emotion-aware mic processor.")
        return MicrophoneProcessorWithSER()
    except ImportError:
        log.info("SpeechBrain not installed — using basic prosody mic processor.")
        return MicrophoneProcessor()


logging.basicConfig(
    level=logging.INFO,
    format="[BrowSync] %(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("browsync")

DEFAULT_PORT = 7720
DONATION_DIR = Path("data/sessions/donated")

# Filename tags come from user input, so keep them to characters that cannot
# escape the directory or break the shell.
_TAG_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def _sanitise_tag(tag: str) -> str:
    return _TAG_SAFE.sub("", tag)[:32]


def _donation_dir() -> Path:
    """
    Resolve (and create on demand) the donation directory.

    This used to run `DONATION_DIR.mkdir()` at module import, so merely
    importing the server — which training/tests do, for assemble_inputs — had
    the side effect of creating directories in whatever the working directory
    happened to be.
    """
    DONATION_DIR.mkdir(parents=True, exist_ok=True)
    return DONATION_DIR

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# How long a VRCFT frame is considered "fresh" before we treat eye/face as absent
VRCFT_STALE_THRESHOLD = 0.5   # seconds

# Hysteresis: source must be absent for this long before mode degrades
HYSTERESIS_SECS = 0.300   # 300ms

# Crossfade duration on mode transition (blend pre-smoother targets)
CROSSFADE_SECS = 0.150    # 150ms

# GRU residual median filter window (frames)
MEDIAN_WINDOW = 5

# Rolling window for per-AU variance in get_calibration response
AU_VARIANCE_WINDOW = 270  # ~3s at 90fps


# ---------------------------------------------------------------------------
# Input assembly
# ---------------------------------------------------------------------------

_HEAD_NAMES    = set(HEAD_MOTION_FEATURES)
_PROSODY_NAMES = set(PROSODY_FEATURES)


def assemble_inputs(
    vrcft_inputs: dict,           # latest from VRCFT client (may be empty)
    prosody_dict: dict,           # from MicrophoneProcessor
    head_array: np.ndarray,       # (11,) from HeadMotionTracker
) -> np.ndarray:
    """
    Merge all data sources into a single (NUM_INPUTS,) feature vector.
    VRCFT provides eye/face; prosody comes from mic; head from OpenVR (via Python).
    """
    vec = np.zeros(NUM_INPUTS, dtype=np.float32)

    # VRCFT eye + face features
    for name, idx in INPUT_INDEX.items():
        if name not in _HEAD_NAMES and name not in _PROSODY_NAMES:
            if name in vrcft_inputs:
                vec[idx] = float(vrcft_inputs[name])

    # Mic prosody features
    for name, val in prosody_dict.items():
        idx = INPUT_INDEX.get(name)
        if idx is not None:
            vec[idx] = float(val)

    # Head motion features (from Python OpenVR tracker)
    for i, name in enumerate(HEAD_MOTION_FEATURES):
        idx = INPUT_INDEX.get(name)
        if idx is not None:
            vec[idx] = head_array[i]

    return vec


def inject_frame_deltas(vec: np.ndarray, prev: np.ndarray) -> None:
    """
    Compute eye/jaw frame-to-frame deltas in-place (matches record_session.py).

    Also fills PitchDelta2 / EnergyDelta2. Those two features were previously
    never written by any live code path, so they sat at exactly 0.0 during
    inference while the synthetic training data supplied real values — the model
    could learn to lean on a signal that is always zero in production. They are
    defined here as the frame-to-frame change in the corresponding first
    derivative, and data/synthetic/generate_synthetic.py reproduces this exactly.
    """
    vec[INPUT_INDEX["EyeOpenessDeltaLeft"]]  = float(np.clip(
        vec[INPUT_INDEX["EyeOpenessLeft"]]  - prev[INPUT_INDEX["EyeOpenessLeft"]],  -1.0, 1.0))
    vec[INPUT_INDEX["EyeOpenessDeltaRight"]] = float(np.clip(
        vec[INPUT_INDEX["EyeOpenessRight"]] - prev[INPUT_INDEX["EyeOpenessRight"]], -1.0, 1.0))
    vec[INPUT_INDEX["JawOpenDelta"]]         = float(np.clip(
        vec[INPUT_INDEX["JawOpen"]]         - prev[INPUT_INDEX["JawOpen"]],         -1.0, 1.0))

    vec[INPUT_INDEX["PitchDelta2"]]  = float(np.clip(
        vec[INPUT_INDEX["PitchDelta"]]  - prev[INPUT_INDEX["PitchDelta"]],  -1.0, 1.0))
    vec[INPUT_INDEX["EnergyDelta2"]] = float(np.clip(
        vec[INPUT_INDEX["EnergyDelta"]] - prev[INPUT_INDEX["EnergyDelta"]], -1.0, 1.0))


def _offer(q: asyncio.Queue, msg: str) -> None:
    """
    Put `msg` on a bounded queue, discarding the oldest entry if it is full.

    This runs ON the event loop, scheduled via call_soon_threadsafe. Scheduling
    `q.put_nowait` directly meant the caller's try/except only guarded the
    *scheduling*, never the deferred call — so a client that stalled for more
    than ~110ms (10 frames at 90fps) raised an unhandled QueueFull inside the
    loop callback on every subsequent frame.

    Dropping the oldest rather than the newest is deliberate: this is a realtime
    pose stream, so a late consumer should catch up on current values rather
    than replay a backlog of stale ones.
    """
    try:
        q.put_nowait(msg)
    except asyncio.QueueFull:
        try:
            q.get_nowait()
            q.put_nowait(msg)
        except (asyncio.QueueEmpty, asyncio.QueueFull):
            pass


def determine_mode(
    has_model: bool,
    eye_face_active: bool,
    mic_active: bool,
    head_active: bool,
    requested_mode: str,
) -> str:
    """
    Determine the effective inference mode based on available sources.
    'requested_mode' is what the user set — actual mode may be downgraded.
    """
    if requested_mode == "noise_only":
        return "noise_only"

    if not eye_face_active and not mic_active and not head_active:
        return "noise_only"

    if not eye_face_active:
        if mic_active and head_active:
            return "mic_head"
        if head_active:
            return "head_only"
        return "mic_head"   # mic only (head features will be zero)

    # We have eye/face data
    if has_model and requested_mode == "ml":
        return "ml"

    return "rules_only"


# ---------------------------------------------------------------------------
# Per-client session (now receives pushes, optionally sends VRCFT data)
# ---------------------------------------------------------------------------

class ClientSession:
    def __init__(self):
        self.last_vrcft_inputs: dict = {}
        self.last_vrcft_ts: float = 0.0
        self.requested_mode: str = "ml"
        self.donation_session_id: Optional[str] = None
        self.donation_file = None

    @property
    def vrcft_fresh(self) -> bool:
        return (time.monotonic() - self.last_vrcft_ts) < VRCFT_STALE_THRESHOLD

    def close(self):
        if self.donation_file:
            self.donation_file.close()
            self.donation_file = None


# ---------------------------------------------------------------------------
# Core inference engine (shared across all clients)
# ---------------------------------------------------------------------------

class InferenceEngine:
    """
    Runs the inference pipeline at 90fps in a background thread.
    Clients subscribe and receive output via asyncio queues.
    """

    TARGET_FPS = 90.0
    TARGET_DT  = 1.0 / TARGET_FPS

    def __init__(
        self,
        onnx_path: Optional[Path],
        head_tracker: HeadMotionTracker,
        mic: MicrophoneProcessor,
        preview,
    ):
        self.head_tracker = head_tracker
        self.mic          = mic
        self.preview      = preview

        self.has_model    = False
        self._inference: Optional[BrowSyncInference] = None
        self._load_model(onnx_path)

        self._rule_est = RuleBasedEstimator()
        self._recorder = SessionWriter()
        self._smoother = BrowSmoother()

        # Shared latest output — written by inference thread, read by WS handler
        self._latest_outputs: np.ndarray = np.zeros(len(BROW_OUTPUTS), dtype=np.float32)
        self._latest_mode: str = "noise_only"
        self._lock = threading.Lock()

        # VRCFT input — updated by WS handler, read by inference thread
        self._vrcft_inputs: dict = {}
        self._vrcft_ts: float = 0.0
        self._vrcft_lock = threading.Lock()

        # Subscriber queues (asyncio) — one per connected WS client
        self._subscribers: list[asyncio.Queue] = []
        self._sub_lock = threading.Lock()

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        # FPS tracking
        self._frame_count: int = 0
        self._fps_window: deque = deque()

        # --- Hysteresis: track when each source went absent ---
        self._absent_since: dict[str, Optional[float]] = {
            "eye_face": None,
            "mic":      None,
            "head":     None,
        }

        # --- Mode crossfade state (inference-thread-local) ---
        self._current_mode: str = "noise_only"
        self._crossfade_start: Optional[float] = None
        self._crossfade_from: Optional[np.ndarray] = None

        # --- GRU residual median filter ---
        self._gru_residual_buf: deque = deque(maxlen=MEDIAN_WINDOW)

        # --- Per-AU output history for variance tracking ---
        self._au_output_history: deque = deque(maxlen=AU_VARIANCE_WINDOW)

        # --- Source change tracking for event logging ---
        self._last_eye_face_active: bool = False
        self._last_mic_active: bool      = False
        self._last_head_active: bool     = False

        self._requested_mode: str = "ml"
        self._prev_inputs: Optional[np.ndarray] = None
        self._input_frame_count: int = 0

        # --- Session event log (crash-safe: append + flush per event) ---
        self._session_log = self._open_session_log()
        atexit.register(self._atexit_close_log)

    # -- Session event logging -----------------------------------------------

    def _open_session_log(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = LOG_DIR / f"session_{ts}.jsonl"
        try:
            f = open(path, "a", encoding="utf-8")
            self._write_log_record(f, "session_start", {})
            log.info(f"Session log: {path}")
            return f
        except Exception as e:
            log.warning(f"Could not open session log: {e}")
            return None

    def _write_log_record(self, f, event: str, payload: dict):
        try:
            record = {"ts": time.time(), "event": event, **payload}
            f.write(json.dumps(record) + "\n")
            f.flush()
        except Exception:
            pass

    def _log_event(self, event: str, payload: dict):
        if self._session_log is not None:
            self._write_log_record(self._session_log, event, payload)

    def _close_session_log(self):
        if self._session_log is not None:
            self._log_event("session_end", {})
            try:
                self._session_log.close()
            except Exception:
                pass
            self._session_log = None

    def _atexit_close_log(self):
        """Called on process exit (clean or crash) to flush the log."""
        if self._session_log is not None:
            try:
                self._log_event("process_exit", {})
                self._session_log.flush()
                self._session_log.close()
            except Exception:
                pass

    # -- Hysteresis ----------------------------------------------------------

    def _effective_active(self, key: str, actual: bool, now: float) -> bool:
        """Return True if source is active, with a 300ms hysteresis on loss."""
        if actual:
            self._absent_since[key] = None
            return True
        if self._absent_since[key] is None:
            self._absent_since[key] = now
        return (now - self._absent_since[key]) < HYSTERESIS_SECS

    # -- Calibration state ---------------------------------------------------

    def _calibration_phase(self) -> str:
        """Overall calibration phase: settling | locked | degraded.

        `waiting_for_pose` is deliberately NOT "settling": SteamVR can be up
        with the headset asleep, and reporting that as settling left the UI
        showing "calibrating" forever with nothing actually in progress.
        """
        if getattr(self.head_tracker, "waiting_for_pose", False):
            return "degraded"
        if self.head_tracker.settling or self.mic.settling:
            return "settling"
        if self.head_tracker.calibrated and self.mic.is_available:
            return "locked"
        return "degraded"

    def get_calibration_status(self) -> dict:
        """Return calibration state and per-AU output variance for get_calibration WS handler."""
        phase = self._calibration_phase()
        if len(self._au_output_history) >= 10:
            arr = np.array(list(self._au_output_history))
            au_variance = {
                name: round(float(np.var(arr[:, i])), 6)
                for i, name in enumerate(BROW_OUTPUTS)
            }
        else:
            au_variance = {name: 0.0 for name in BROW_OUTPUTS}
        return {
            "phase":           phase,
            "head_calibrated": self.head_tracker.calibrated,
            "head_settling":   self.head_tracker.settling,
            "head_status":     getattr(self.head_tracker, "status_text", "unknown"),
            "head_waiting_for_pose": getattr(self.head_tracker, "waiting_for_pose", False),
            "head_ready_in_ms": self.head_tracker.ready_in_ms,
            "mic_settling":    self.mic.settling,
            "mic_ready_in_ms": self.mic.ready_in_ms,
            "au_variance":     au_variance,
        }

    # -- Model loading -------------------------------------------------------

    def _load_model(self, onnx_path: Optional[Path]):
        if not onnx_path or not Path(onnx_path).exists():
            # The model ships as a release asset rather than in the repo, so a
            # fresh clone legitimately has no model. Say where to get it instead
            # of a bare warning that looks like a failure.
            log.warning(
                "No ONNX model found — running on the rule-based estimator only. "
                "Brows still work; the model refines them. Download "
                "browsync-model.zip from "
                "https://github.com/SillyNickDev/browsinc/releases and unzip "
                "both files into models/, or train one with: "
                "python data/synthetic/generate_synthetic.py && python -m training.train"
            )
            return
        try:
            import onnxruntime as ort
            # residual_scale comes from the model file, so a model trained with
            # a different scale is served with that scale automatically.
            norm_stats, _, _, residual_scale = load_from_onnx_metadata(onnx_path)
            ort_sess = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )

            class _OrtInf(BrowSyncInference):
                def __init__(self_i):
                    self_i.norm_stats     = norm_stats
                    self_i.residual_scale = residual_scale
                    self_i._ort           = ort_sess
                    self_i._buffer        = np.zeros(
                        (SEQUENCE_LENGTH, NUM_INPUTS), dtype=np.float32
                    )
                    self_i._primed        = False
                    self_i._last_residual = np.zeros(len(BROW_OUTPUTS), dtype=np.float32)

                def push_frame(self_i, raw_inputs, rule_est):
                    normed = self_i.norm_stats.normalise(raw_inputs)
                    if not self_i._primed:
                        # See BrowSyncInference.push_frame — avoid 333ms of
                        # reacting to a fabricated all-zeros history.
                        self_i._buffer[:] = normed
                        self_i._primed    = True
                    else:
                        self_i._buffer[:-1] = self_i._buffer[1:]
                        self_i._buffer[-1]  = normed
                    seq = self_i._buffer[np.newaxis]
                    res = self_i._ort.run(None, {"input_sequence": seq})[0].squeeze(0)
                    self_i._last_residual = res  # store for external median filtering
                    return np.clip(
                        rule_est + res * self_i.residual_scale, 0.0, 1.0
                    ).astype(np.float32)

                def reset_buffer(self_i):
                    self_i._buffer[:]        = 0.0
                    self_i._primed           = False
                    self_i._last_residual[:] = 0.0

            self._inference = _OrtInf()
            self.has_model  = True
            log.info(
                f"Model loaded from {onnx_path} (residual_scale={residual_scale:.3f})"
            )
        except Exception as e:
            log.error(f"Failed to load ONNX model: {e}")

    # -- Subscriber management -----------------------------------------------

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=10)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def update_vrcft(self, inputs: dict):
        with self._vrcft_lock:
            self._vrcft_inputs = inputs
            self._vrcft_ts = time.monotonic()

    def set_requested_mode(self, mode: str):
        self._requested_mode = mode

    def reset_buffer(self):
        if self._inference:
            self._inference.reset_buffer()
        self._gru_residual_buf.clear()

    # -- Recording -----------------------------------------------------------

    def start_recording(self, subject: str = "") -> dict:
        """
        Begin teeing assembled input frames to a session file.

        Recording runs alongside normal inference — the user keeps their brows
        while contributing data. Returns a dict describing the outcome.
        """
        if self._recorder.is_recording:
            return {"status": "already_recording",
                    "path": str(self._recorder.path)}

        # session_id is written into every frame and is echoed in the upload
        # metadata, so it must be an opaque UUID. The subject tag stays in the
        # local FILENAME only — putting it in session_id would publish whatever
        # the user typed to a public dataset.
        session_id = f"recorded_{uuid.uuid4().hex}"
        tag        = f"_{_sanitise_tag(subject)}" if subject else ""
        path       = _donation_dir() / f"recorded{tag}_{uuid.uuid4().hex[:12]}.jsonl"

        sources = {
            "eye_face": (time.monotonic() - self._vrcft_ts) < VRCFT_STALE_THRESHOLD,
            "mic":      self.mic.is_available and not self.mic.settling,
            "head":     self.head_tracker.is_available,
        }
        self._recorder.start(path, session_id, sources)
        self._log_event("recording_start", {"session_id": session_id, **sources})
        log.info(f"[Recording] Started -> {path}")
        return {"status": "recording", "session_id": session_id, "path": str(path)}

    def stop_recording(self) -> dict:
        """Close the current recording and return a summary."""
        summary = self._recorder.stop()
        if summary is None:
            return {"status": "not_recording"}

        self._log_event("recording_stop", {
            "session_id":  summary.session_id,
            "frame_count": summary.frame_count,
            "duration_s":  round(summary.duration_s, 1),
        })
        log.info(
            f"[Recording] Stopped — {summary.frame_count} frames "
            f"({summary.duration_s:.0f}s) -> {summary.path}"
        )
        return {
            "status":      "stopped",
            "session_id":  summary.session_id,
            "path":        str(summary.path),
            "frame_count": summary.frame_count,
            "duration_s":  summary.duration_s,
            "is_useful":   summary.is_useful,
        }

    @property
    def is_recording(self) -> bool:
        return self._recorder.is_recording

    @property
    def recording_frames(self) -> int:
        return self._recorder.frame_count

    @property
    def recording_elapsed_s(self) -> float:
        return self._recorder.elapsed_s

    def recalibrate(self, target: str) -> dict:
        """
        Reset one or more subsystems. Returns a dict describing the ack payload.
        target: "head" | "mic" | "gru" | "all"
        If all sources are offline (noise_only), returns status "deferred".
        """
        head_avail = self.head_tracker.is_available
        mic_avail  = self.mic.is_available
        any_avail  = head_avail or mic_avail

        do_head = target in ("head", "all")
        do_mic  = target in ("mic",  "all")
        do_gru  = target in ("gru",  "all")

        if not any_avail and target == "all":
            return {"target": target, "status": "deferred", "ready_in_ms": None}

        if do_head:
            self.head_tracker.recalibrate()
            self._log_event("calibration_start", {"target": "head"})
        if do_mic:
            self.mic.recalibrate()
            self._log_event("calibration_start", {"target": "mic"})
        if do_gru:
            self.reset_buffer()
            self._log_event("calibration_start", {"target": "gru"})

        if target == "gru":
            return {"target": "gru", "status": "ready", "ready_in_ms": 0}
        if target == "head":
            return {"target": "head", "status": "settling", "ready_in_ms": 2500}
        if target == "mic":
            # `or 10000` reported a 10s wait whenever ready_in_ms was legitimately
            # 0, i.e. exactly when the mic was already settled.
            ready = self.mic.ready_in_ms
            return {"target": "mic", "status": "settling",
                    "ready_in_ms": ready if ready is not None else 10000}
        return {"target": "all", "status": "settling", "ready_in_ms": 10000}

    # -- Engine lifecycle ----------------------------------------------------

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="BrowSync-Engine", daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        self._close_session_log()

    # -- Inference loop (background thread) ----------------------------------

    def _run(self):
        last_t = time.monotonic()

        while not self._stop.is_set():
            now    = time.monotonic()
            dt     = now - last_t
            last_t = now

            outputs, mode = self._step(dt, now)

            with self._lock:
                self._latest_outputs = outputs
                self._latest_mode    = mode

            # Push to all subscribers via their asyncio queues
            if self._loop and self._loop.is_running():
                msg = self._build_message(outputs, mode)
                with self._sub_lock:
                    for q in list(self._subscribers):
                        try:
                            self._loop.call_soon_threadsafe(_offer, q, msg)
                        except RuntimeError:
                            # Loop shut down between the is_running() check and here.
                            pass

            # Update preview
            self._update_preview(outputs, mode)

            # Frame budget sleep
            elapsed = time.monotonic() - now
            sleep   = self.TARGET_DT - elapsed
            if sleep > 0:
                time.sleep(sleep)

    def _step(self, dt: float, now: float) -> tuple[np.ndarray, str]:
        # Gather raw source states
        head_frame   = self.head_tracker.latest
        head_actual  = self.head_tracker.is_available
        head_array   = head_frame.to_array()

        prosody      = self.mic.latest
        mic_actual   = self.mic.is_available and not self.mic.settling

        with self._vrcft_lock:
            vrcft_inputs = dict(self._vrcft_inputs)
            vrcft_fresh  = (now - self._vrcft_ts) < VRCFT_STALE_THRESHOLD

        eye_face_actual = vrcft_fresh and bool(vrcft_inputs)

        # Apply hysteresis: source stays "active" for HYSTERESIS_SECS after it drops
        eye_face_active = self._effective_active("eye_face", eye_face_actual, now)
        mic_active      = self._effective_active("mic",      mic_actual,      now)
        head_active     = self._effective_active("head",     head_actual,     now)

        # Log source changes
        if eye_face_active != self._last_eye_face_active:
            self._log_event("source_change", {"source": "eye_face", "active": eye_face_active})
            self._last_eye_face_active = eye_face_active
        if mic_active != self._last_mic_active:
            self._log_event("source_change", {"source": "mic", "active": mic_active})
            self._last_mic_active = mic_active
        if head_actual != self._last_head_active:
            self._log_event("source_change", {"source": "head", "active": head_actual})
            self._last_head_active = head_actual

        mode = determine_mode(
            self.has_model, eye_face_active, mic_active, head_active, self._requested_mode
        )

        # Detect mode change → start crossfade and log
        if mode != self._current_mode:
            self._log_event("mode_switch", {"from": self._current_mode, "to": mode})
            # Capture current smoothed positions as the crossfade start point
            self._crossfade_from  = self._smoother._positions.copy()
            self._crossfade_start = now
            self._current_mode    = mode

        # --- Compute raw pre-smoother targets ---

        if mode == "noise_only":
            dummy   = BrowFrame(timestamp_ms=0, inputs=np.zeros(NUM_INPUTS, dtype=np.float32))
            raw_out = self._rule_est.estimate(dummy, dt_seconds=dt)

        else:
            prosody_dict = prosody.to_feature_dict() if mic_actual else {}
            inputs = assemble_inputs(
                vrcft_inputs if eye_face_active else {},
                prosody_dict,
                head_array,
            )

            if self._input_frame_count > 0 and self._prev_inputs is not None:
                inject_frame_deltas(inputs, self._prev_inputs)

            if self._prev_inputs is None:
                self._prev_inputs = np.zeros(NUM_INPUTS, dtype=np.float32)
            np.copyto(self._prev_inputs, inputs)
            self._input_frame_count += 1

            # Recording tee. This is deliberately the SAME vector inference is
            # about to consume — deltas already injected — so a recorded frame
            # is byte-identical to what the model saw. Recording through a
            # second assembly path is how training and serving drift apart.
            if self._recorder.is_recording:
                self._recorder.write(inputs, timestamp_ms=time.time() * 1000)

            frame    = BrowFrame(timestamp_ms=time.time() * 1000, inputs=inputs)
            # estimate_baseline() == estimate() + head-motion rules. Training
            # computes the baseline through the same call, so the residual the
            # model learned is applied on top of the baseline it was trained
            # against. These used to diverge: head motion contributes up to ~1.0
            # to the inner brow and was only ever applied at inference.
            rule_out = self._rule_est.estimate_baseline(
                frame, dt_seconds=dt, include_head=head_actual
            )

            if mode == "mic_head":
                rule_out *= 0.7
                raw_out   = rule_out

            elif mode == "ml" and self._inference is not None:
                # Run GRU; the residual is stored in _inference._last_residual
                self._inference.push_frame(inputs, rule_out)
                raw_res = self._inference._last_residual.copy()

                # Median filter over rolling window to suppress single-frame spikes
                self._gru_residual_buf.append(raw_res)
                if len(self._gru_residual_buf) >= 3:
                    filtered_res = np.median(
                        np.array(list(self._gru_residual_buf)), axis=0
                    ).astype(np.float32)
                else:
                    filtered_res = raw_res

                raw_out = np.clip(
                    rule_out + filtered_res * self._inference.residual_scale,
                    0.0, 1.0,
                ).astype(np.float32)

            else:
                raw_out = rule_out

        # --- Apply crossfade (blend pre-smoother targets at mode transitions) ---

        if self._crossfade_start is not None and self._crossfade_from is not None:
            elapsed = now - self._crossfade_start
            if elapsed < CROSSFADE_SECS:
                alpha   = elapsed / CROSSFADE_SECS
                raw_out = (alpha * raw_out + (1.0 - alpha) * self._crossfade_from).astype(np.float32)
            else:
                self._crossfade_start = None
                self._crossfade_from  = None

        # --- Smooth and record ---
        smoothed = self._smoother.smooth(raw_out, dt)
        self._au_output_history.append(smoothed.copy())

        return smoothed, mode

    def _build_message(self, outputs: np.ndarray, mode: str) -> str:
        return json.dumps({
            "type": "brow",
            "ts": time.time() * 1000,
            "outputs": {
                name: round(float(outputs[i]), 4)
                for i, name in enumerate(BROW_OUTPUTS)
            },
            "mode": mode,
            "head_tracking": self.head_tracker.is_available,
            "mic_active":    self.mic.is_available,
        })

    def _update_preview(self, outputs: np.ndarray, mode: str):
        now = time.monotonic()
        self._fps_window.append(now)
        while self._fps_window and now - self._fps_window[0] > 2.0:
            self._fps_window.popleft()

        status = PreviewStatus(
            mode=mode,
            eye_face_active=(now - self._vrcft_ts) < VRCFT_STALE_THRESHOLD,
            mic_active=self.mic.is_available and not self.mic.settling,
            head_active=self.head_tracker.is_available and self.head_tracker.calibrated,
            calibrating=self.head_tracker.settling,
            mic_settling=self.mic.settling,
            head_ready_in_ms=self.head_tracker.ready_in_ms,
            mic_ready_in_ms=self.mic.ready_in_ms,
            frames_per_sec=len(self._fps_window) / 2.0,
            outputs={name: float(outputs[i]) for i, name in enumerate(BROW_OUTPUTS)},
            model_loaded=self.has_model,
            calib_phase=self._calibration_phase(),
            head_status=getattr(self.head_tracker, "status_text", "unavailable"),
            recording=self._recorder.is_recording,
            recording_frames=self._recorder.frame_count,
            recording_elapsed_s=self._recorder.elapsed_s,
        )
        self.preview.update(status)

    @property
    def latest(self) -> tuple[np.ndarray, str]:
        with self._lock:
            return self._latest_outputs.copy(), self._latest_mode


# ---------------------------------------------------------------------------
# WebSocket server
# ---------------------------------------------------------------------------

class BrowSyncServer:

    def __init__(self, onnx_path: Optional[Path] = None, port: int = DEFAULT_PORT, preview=None):
        self.port = port

        self._head    = HeadMotionTracker(target_fps=90.0)
        self._mic     = _make_mic_processor()
        self._preview = preview if preview is not None else _NullPreview()
        self._engine  = InferenceEngine(onnx_path, self._head, self._mic, self._preview)

        self._head.start()
        self._mic.start()

        log.info("Head motion tracker started.")
        log.info("Microphone processor started.")

        # Load donation config
        self._hf_repo_id: str = ""
        try:
            with open("config.json", encoding="utf-8") as f:
                cfg = json.load(f)
            self._hf_repo_id = cfg.get("donation", {}).get("hf_repo_id", "")
        except Exception:
            pass

    def recalibrate_head(self) -> None:
        self._engine.recalibrate("head")

    def recalibrate(self, target: str) -> None:
        self._engine.recalibrate(target)

    def start_recording(self, subject: str = "") -> dict:
        return self._engine.start_recording(subject)

    def stop_recording(self) -> dict:
        return self._engine.stop_recording()

    @property
    def is_recording(self) -> bool:
        return self._engine.is_recording

    def donate_sessions(self) -> str:
        """
        Upload consented recordings through the ingest endpoint.

        Replaces the old direct-to-Hub path, which required every contributor to
        hold a write token for the dataset. The token now lives server-side in
        the ingest Space; see ingest_space/README.md.
        """
        from inference.consent import ConsentState
        from inference.donation import DonationClient

        consent = ConsentState.load()
        if not consent.allows_upload:
            return "Data sharing is not enabled — nothing was uploaded."

        client = DonationClient()
        if not client.is_configured:
            return "No donation.ingest_url configured in config.json."

        pending = list(DonationClient.pending_sessions(_donation_dir()))
        if not pending:
            return "No new recordings to share. Press Ctrl+R to record one."

        results = client.upload_pending(_donation_dir(), consent)
        ok      = [r for r in results if r.ok]
        failed  = [r for r in results if not r.ok]

        frames = sum(r.frames for r in ok)
        if not failed:
            return f"Shared {len(ok)} session(s), {frames:,} frames. Thank you."

        first = failed[0].message
        return (
            f"Shared {len(ok)}/{len(results)} session(s). "
            f"{len(failed)} failed ({first}). They stay on disk and will retry."
        )

    def donate_to_hub(self) -> str:
        """
        Upload all local donation files to the configured Hugging Face dataset repo.
        Requires HF_TOKEN environment variable and hf_repo_id in config.json.
        Returns a status message string.
        """
        if not self._hf_repo_id:
            return "No hf_repo_id configured in config.json."

        token = os.environ.get("HF_TOKEN")
        if not token:
            return "HF_TOKEN environment variable not set."

        try:
            from huggingface_hub import HfApi
        except ImportError:
            return "huggingface_hub package not installed. Run: pip install huggingface_hub"

        files = list(DONATION_DIR.glob("*.jsonl"))
        if not files:
            return "No donation files to upload."

        api = HfApi(token=token)
        uploaded = 0
        for f in files:
            try:
                api.upload_file(
                    path_or_fileobj=str(f),
                    path_in_repo=f"sessions/{f.name}",
                    repo_id=self._hf_repo_id,
                    repo_type="dataset",
                )
                uploaded += 1
                log.info(f"[Donation] Uploaded {f.name}")
            except Exception as e:
                log.warning(f"[Donation] Failed to upload {f.name}: {e}")

        return f"Uploaded {uploaded}/{len(files)} session files to {self._hf_repo_id}."

    async def handle_client(self, ws):
        log.info(f"Client connected: {ws.remote_address}")
        session = ClientSession()
        sub_q   = self._engine.subscribe()

        # Send initial reset
        self._engine.reset_buffer()

        recv_task = asyncio.create_task(self._recv_loop(ws, session))
        send_task = asyncio.create_task(self._send_loop(ws, sub_q))

        done, pending = await asyncio.wait(
            [recv_task, send_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()

        self._engine.unsubscribe(sub_q)
        session.close()
        log.info(f"Client disconnected: {ws.remote_address}")

    async def _send_loop(self, ws, q: asyncio.Queue):
        """Push inference output to the client as fast as the engine produces it."""
        try:
            while True:
                msg = await q.get()
                await ws.send(msg)
        except Exception:
            pass

    async def _recv_loop(self, ws, session: ClientSession):
        """Receive VRCFT frames and control messages from the client."""
        try:
            async for message in ws:
                try:
                    msg = json.loads(message)
                    t   = msg.get("type", "frame")

                    if t == "ping":
                        await ws.send(json.dumps({"type": "pong"}))

                    elif t == "reset":
                        self._engine.reset_buffer()
                        self._head.recalibrate()
                        await ws.send(json.dumps({"type": "reset_ack"}))

                    elif t == "recalibrate_head":
                        # Legacy message — kept for VRCFT plugin backward compat
                        self._engine.recalibrate("head")
                        await ws.send(json.dumps({"type": "recalibrate_head_ack"}))

                    elif t == "recalibrate":
                        target = msg.get("target", "all")
                        ack    = self._engine.recalibrate(target)
                        await ws.send(json.dumps({"type": "recalibrate_ack", **ack}))

                    elif t == "set_mode":
                        session.requested_mode = msg.get("mode", "ml")
                        self._engine.set_requested_mode(session.requested_mode)
                        await ws.send(json.dumps({"type": "mode_ack", "mode": session.requested_mode}))

                    elif t == "get_status":
                        _, mode = self._engine.latest
                        await ws.send(json.dumps({
                            "type":          "status",
                            "mode":          mode,
                            "head_tracking": self._head.is_available,
                            "mic_active":    self._mic.is_available,
                            "model_loaded":  self._engine.has_model,
                        }))

                    elif t == "get_calibration":
                        calib = self._engine.get_calibration_status()
                        await ws.send(json.dumps({"type": "calibration", **calib}))

                    elif t == "start_recording":
                        ack = self._engine.start_recording(msg.get("subject", ""))
                        await ws.send(json.dumps({"type": "recording_ack", **ack}))

                    elif t == "stop_recording":
                        ack = self._engine.stop_recording()
                        await ws.send(json.dumps({"type": "recording_ack", **ack}))

                    elif t in ("frame", "labelled_frame"):
                        inputs = msg.get("inputs", {})
                        self._engine.update_vrcft(inputs)

                        if t == "labelled_frame":
                            await self._handle_donation(msg, session, inputs)

                except (json.JSONDecodeError, Exception) as e:
                    log.debug(f"Recv error: {e}")

        except websockets.exceptions.ConnectionClosed:
            pass

    async def _handle_donation(self, msg: dict, session: ClientSession, inputs: dict):
        gt      = msg.get("brow_ground_truth", {})
        consent = msg.get("consent_version")
        if not (consent and gt):
            return

        if not session.donation_session_id:
            sid = str(uuid.uuid4())
            session.donation_session_id = sid
            session.donation_file = open(
                _donation_dir() / f"{sid}.jsonl", "w", encoding="utf-8"
            )

        head_array   = self._head.latest.to_array()
        prosody      = self._mic.latest.to_feature_dict()
        full_inputs  = assemble_inputs(inputs, prosody, head_array)

        record = {
            "timestamp_ms":   msg.get("ts"),
            "inputs":         full_inputs.tolist(),
            "targets":        [gt.get(name, 0.0) for name in BROW_OUTPUTS],
            "has_labels":     True,
            # Hardware ground truth from a Quest Pro — the only client path that
            # produces real brow labels. Marked explicitly so training weights it
            # at 1.0 rather than inferring it from has_labels.
            "label_source":   LABEL_SOURCE_QUEST_PRO,
            "session_id":     session.donation_session_id,
            "consent_version": consent,
        }
        if session.donation_file:
            session.donation_file.write(json.dumps(record) + "\n")
            session.donation_file.flush()

    async def run(self):
        loop = asyncio.get_running_loop()
        self._engine.set_loop(loop)
        self._engine.start()

        log.info(f"BrowSync server starting on ws://localhost:{self.port}")
        async with websockets.serve(self.handle_client, "localhost", self.port):
            log.info(
                f"Listening | Model: {'loaded' if self._engine.has_model else 'not found'} | "
                f"SteamVR: {'active' if self._head.is_available else 'unavailable'} | "
                f"Mic: {'active' if self._mic.is_available else 'unavailable'}"
            )
            await asyncio.Future()

    def shutdown(self):
        self._engine.stop()
        self._head.stop()
        self._mic.stop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="BrowSync inference server")
    parser.add_argument("--model",   type=Path, default=Path("models/browsync.onnx"))
    parser.add_argument("--port",    type=int,  default=DEFAULT_PORT)
    parser.add_argument("--no-tui",  action="store_true",
                        help="Headless mode: disable terminal UI, log to console instead")
    args = parser.parse_args()

    if args.no_tui:
        server = BrowSyncServer(onnx_path=args.model, port=args.port)
        try:
            asyncio.run(server.run())
        except KeyboardInterrupt:
            log.info("Shutting down.")
        finally:
            server.shutdown()
    else:
        from TUI.tui import BrowSyncApp, _TUIBridge
        from textual.logging import TextualHandler

        file_handler = logging.FileHandler("browsync.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(
            "[BrowSync] %(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
        ))
        for h in logging.root.handlers[:]:
            logging.root.removeHandler(h)
        logging.root.addHandler(TextualHandler())
        logging.root.addHandler(file_handler)

        bridge  = _TUIBridge()
        server  = BrowSyncServer(onnx_path=args.model, port=args.port, preview=bridge)
        app     = BrowSyncApp(
            server_run_coro=server.run(),
            on_recalibrate=server.recalibrate,
            on_donate=server.donate_sessions,
            on_start_recording=server.start_recording,
            on_stop_recording=server.stop_recording,
        )
        bridge.set_app(app)
        try:
            app.run()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
