"""
BrowSync — Direct Quest face tracking recorder (raw OpenXR).

Reads raw face expression weights from the Meta Quest via the
XR_FB_face_tracking2 OpenXR extension, completely bypassing VRCFT.
This gives you the unprocessed hardware AU values before VRCFT's
normalization, calibration, and UnifiedExpressions remapping.

Quest Pro advantage: brow AUs (INNER_BROW_RAISER, OUTER_BROW_RAISER,
BROW_LOWERER) are captured as labeled targets (has_labels=True).
Quest 3 face-tracking data is saved unlabeled (no brow hardware).

Prerequisites:
  1. Meta Quest Link (USB or Air Link) must be running with the Quest connected.
  2. Meta's OpenXR runtime must be the *active* runtime:
       Oculus app -> Settings -> General -> "Set Oculus as default OpenXR runtime"
  3. Face tracking must be enabled in the Quest's privacy/permissions settings.
  4. pyopenxr must be installed:  pip install pyopenxr

Usage:
    python data/record_quest_raw.py --subject alice
    python data/record_quest_raw.py --subject alice --no_mic --no_head
    python data/record_quest_raw.py --output data/sessions/donated/
    python data/record_quest_raw.py --val

Press Ctrl+C to stop and save.
"""

import argparse
import ctypes
import json
import sys
import time
import threading
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import xr
except ImportError:
    print("[quest_recorder] ERROR: pyopenxr is not installed.")
    print("  pip install pyopenxr")
    sys.exit(1)

from data.schema import (
    BrowFrame, INPUT_INDEX, OUTPUT_INDEX,
    NUM_INPUTS, NUM_BROW_OUTPUTS, HEAD_MOTION_FEATURES,
)
from inference.rules import RuleBasedEstimator


# ---------------------------------------------------------------------------
# Meta face expression indices — index into the 70-element weights array.
# Matches XrFaceExpression2FB enum from the OpenXR spec exactly.
# ---------------------------------------------------------------------------

class FE:
    BROW_LOWERER_L           = 0
    BROW_LOWERER_R           = 1
    CHEEK_PUFF_L             = 2
    CHEEK_PUFF_R             = 3
    CHEEK_RAISER_L           = 4
    CHEEK_RAISER_R           = 5
    CHEEK_SUCK_L             = 6
    CHEEK_SUCK_R             = 7
    CHIN_RAISER_B            = 8
    CHIN_RAISER_T            = 9
    DIMPLER_L                = 10
    DIMPLER_R                = 11
    EYES_CLOSED_L            = 12
    EYES_CLOSED_R            = 13
    EYES_LOOK_DOWN_L         = 14
    EYES_LOOK_DOWN_R         = 15
    EYES_LOOK_LEFT_L         = 16
    EYES_LOOK_LEFT_R         = 17
    EYES_LOOK_RIGHT_L        = 18
    EYES_LOOK_RIGHT_R        = 19
    EYES_LOOK_UP_L           = 20
    EYES_LOOK_UP_R           = 21
    INNER_BROW_RAISER_L      = 22
    INNER_BROW_RAISER_R      = 23
    JAW_DROP                 = 24
    JAW_SIDEWAYS_LEFT        = 25
    JAW_SIDEWAYS_RIGHT       = 26
    JAW_THRUST               = 27
    LID_TIGHTENER_L          = 28
    LID_TIGHTENER_R          = 29
    LIP_CORNER_DEPRESSOR_L   = 30
    LIP_CORNER_DEPRESSOR_R   = 31
    LIP_CORNER_PULLER_L      = 32
    LIP_CORNER_PULLER_R      = 33
    LIP_FUNNELER_LB          = 34
    LIP_FUNNELER_LT          = 35
    LIP_FUNNELER_RB          = 36
    LIP_FUNNELER_RT          = 37
    LIP_PRESSOR_L            = 38
    LIP_PRESSOR_R            = 39
    LIP_PUCKER_L             = 40
    LIP_PUCKER_R             = 41
    LIP_STRETCHER_L          = 42
    LIP_STRETCHER_R          = 43
    LIP_SUCK_LB              = 44
    LIP_SUCK_LT              = 45
    LIP_SUCK_RB              = 46
    LIP_SUCK_RT              = 47
    LIP_TIGHTENER_L          = 48
    LIP_TIGHTENER_R          = 49
    LIPS_TOWARD              = 50
    LOWER_LIP_DEPRESSOR_L    = 51
    LOWER_LIP_DEPRESSOR_R    = 52
    MOUTH_LEFT               = 53
    MOUTH_RIGHT              = 54
    NOSE_WRINKLER_L          = 55
    NOSE_WRINKLER_R          = 56
    OUTER_BROW_RAISER_L      = 57
    OUTER_BROW_RAISER_R      = 58
    UPPER_LID_RAISER_L       = 59
    UPPER_LID_RAISER_R       = 60
    UPPER_LIP_RAISER_L       = 61
    UPPER_LIP_RAISER_R       = 62
    TONGUE_TIP_INTERDENTAL   = 63
    TONGUE_TIP_ALVEOLAR      = 64
    TONGUE_FRONT_DORSAL      = 65
    TONGUE_MID_DORSAL        = 66
    TONGUE_BACK_DORSAL       = 67
    TONGUE_OUT               = 68
    TONGUE_RETREAT           = 69
    COUNT                    = 70


# ---------------------------------------------------------------------------
# Feature mapping: Meta face AU weights -> BrowSync input vector
# ---------------------------------------------------------------------------

def weights_to_input_vec(w: list) -> np.ndarray:
    """
    Map 70 raw Meta face expression weights to the 52-feature input vector.
    Prosody and head features stay zero — filled in later from mic/head sources.
    """
    vec = np.zeros(NUM_INPUTS, dtype=np.float32)

    def s(name: str, val: float):
        idx = INPUT_INDEX.get(name)
        if idx is not None:
            lo = -1.0 if name.startswith("Gaze") else 0.0
            vec[idx] = float(np.clip(val, lo, 1.0))

    eyes_cl = w[FE.EYES_CLOSED_L]
    eyes_cr = w[FE.EYES_CLOSED_R]

    # Meta tracks closure; we store openness
    s("EyeOpenessLeft",  1.0 - eyes_cl)
    s("EyeOpenessRight", 1.0 - eyes_cr)
    s("EyeWideLeft",          w[FE.UPPER_LID_RAISER_L])
    s("EyeWideRight",         w[FE.UPPER_LID_RAISER_R])
    s("EyeSquintLeft",        w[FE.LID_TIGHTENER_L])
    s("EyeSquintRight",       w[FE.LID_TIGHTENER_R])
    s("EyeLidTightenerLeft",  w[FE.LID_TIGHTENER_L])
    s("EyeLidTightenerRight", w[FE.LID_TIGHTENER_R])

    # Gaze: look_up - look_down = vertical, look_right - look_left = horizontal
    s("GazeVerticalLeft",    w[FE.EYES_LOOK_UP_L]    - w[FE.EYES_LOOK_DOWN_L])
    s("GazeVerticalRight",   w[FE.EYES_LOOK_UP_R]    - w[FE.EYES_LOOK_DOWN_R])
    s("GazeHorizontalLeft",  w[FE.EYES_LOOK_RIGHT_L] - w[FE.EYES_LOOK_LEFT_L])
    s("GazeHorizontalRight", w[FE.EYES_LOOK_RIGHT_R] - w[FE.EYES_LOOK_LEFT_R])

    s("BlinkLeft",  1.0 if eyes_cl > 0.80 else 0.0)
    s("BlinkRight", 1.0 if eyes_cr > 0.80 else 0.0)

    s("JawOpen",                  w[FE.JAW_DROP])
    s("MouthOpen",                w[FE.JAW_DROP])
    s("LipCornerPullLeft",        w[FE.LIP_CORNER_PULLER_L])
    s("LipCornerPullRight",       w[FE.LIP_CORNER_PULLER_R])
    s("LipCornerDepressorLeft",   w[FE.LIP_CORNER_DEPRESSOR_L])
    s("LipCornerDepressorRight",  w[FE.LIP_CORNER_DEPRESSOR_R])
    s("CheekPuffLeft",            w[FE.CHEEK_PUFF_L])
    s("CheekPuffRight",           w[FE.CHEEK_PUFF_R])
    s("CheekRaiserLeft",          w[FE.CHEEK_RAISER_L])
    s("CheekRaiserRight",         w[FE.CHEEK_RAISER_R])
    s("LipStretchLeft",           w[FE.LIP_STRETCHER_L])
    s("LipStretchRight",          w[FE.LIP_STRETCHER_R])
    s("TongueOut",                w[FE.TONGUE_OUT])

    return vec


# ---------------------------------------------------------------------------
# Target mapping: Meta brow AUs -> 8 BrowSync brow output values
# (Quest Pro only — Quest 3 gets zeros / rule pseudo-labels instead)
# ---------------------------------------------------------------------------

def weights_to_brow_targets(w: list) -> np.ndarray:
    targets = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)

    def s(name: str, val: float):
        idx = OUTPUT_INDEX.get(name)
        if idx is not None:
            targets[idx] = float(np.clip(val, 0.0, 1.0))

    s("BrowInnerUpLeft",  w[FE.INNER_BROW_RAISER_L])
    s("BrowInnerUpRight", w[FE.INNER_BROW_RAISER_R])
    s("BrowOuterUpLeft",  w[FE.OUTER_BROW_RAISER_L])
    s("BrowOuterUpRight", w[FE.OUTER_BROW_RAISER_R])
    s("BrowLowererLeft",  w[FE.BROW_LOWERER_L])
    s("BrowLowererRight", w[FE.BROW_LOWERER_R])
    # BrowPinch is not a direct Meta AU; 60% of the lowerer is the best approximation
    s("BrowPinchLeft",  w[FE.BROW_LOWERER_L] * 0.60)
    s("BrowPinchRight", w[FE.BROW_LOWERER_R] * 0.60)

    return targets


def _brow_tracking_active(w: list) -> bool:
    """True if any brow AU is non-trivially active (Quest Pro indicator)."""
    return (w[FE.INNER_BROW_RAISER_L] + w[FE.INNER_BROW_RAISER_R] +
            w[FE.OUTER_BROW_RAISER_L] + w[FE.OUTER_BROW_RAISER_R] +
            w[FE.BROW_LOWERER_L]      + w[FE.BROW_LOWERER_R]) > 0.01


# ---------------------------------------------------------------------------
# Minimal D3D11 device (no window, no swap chain — just the device handle
# the OpenXR runtime needs as a graphics binding)
# ---------------------------------------------------------------------------

def _create_d3d11_device() -> ctypes.c_void_p:
    try:
        d3d11 = ctypes.windll.LoadLibrary("d3d11")
    except OSError:
        raise RuntimeError("d3d11.dll not found — is DirectX 11 installed?")

    device = ctypes.c_void_p(0)
    feature_level = (ctypes.c_uint32 * 1)(0xb000)   # D3D_FEATURE_LEVEL_11_0

    hr = d3d11.D3D11CreateDevice(
        None,           # pAdapter (default)
        1,              # D3D_DRIVER_TYPE_HARDWARE
        None,           # Software (unused)
        0,              # Flags
        feature_level,  # pFeatureLevels
        1,
        7,              # D3D11_SDK_VERSION
        ctypes.byref(device),
        None,           # pFeatureLevel output (unused)
        None,           # ppImmediateContext (unused)
    )
    if hr != 0:
        raise RuntimeError(
            f"D3D11CreateDevice failed: HRESULT 0x{hr & 0xFFFFFFFF:08X}\n"
            "  Ensure a compatible GPU with DirectX 11 drivers is present."
        )
    return device


class _D3D11GraphicsBinding(ctypes.Structure):
    """XrGraphicsBindingD3D11KHR — passes a D3D11 device to the session."""
    _fields_ = [
        ("type",   ctypes.c_int32),
        ("next",   ctypes.c_void_p),
        ("device", ctypes.c_void_p),
    ]


XR_TYPE_GRAPHICS_BINDING_D3D11_KHR = 1000027000


# ---------------------------------------------------------------------------
# Session recorder
# ---------------------------------------------------------------------------

class QuestRawRecorder:

    def __init__(self, output_path: Path, session_id: str,
                 use_mic: bool = True, use_head: bool = True):
        self._output_path = output_path
        self._session_id  = session_id
        self._use_mic     = use_mic
        self._use_head    = use_head
        self._mic         = None
        self._head        = None
        self._out_file    = None

        self._frame_count       = 0
        self._brow_frame_count  = 0
        self._start_time        = time.monotonic()
        self._prev_vec          = np.zeros(NUM_INPUTS, dtype=np.float32)
        self._rule_est          = RuleBasedEstimator()

    def start_extra_sources(self):
        if self._use_mic:
            try:
                from inference.microphone import MicrophoneProcessor
                self._mic = MicrophoneProcessor()
                self._mic.start()
                print("[quest_recorder] Microphone started.")
            except Exception as e:
                print(f"[quest_recorder] Mic unavailable: {e}")

        if self._use_head:
            try:
                from inference.head_motion import HeadMotionTracker
                self._head = HeadMotionTracker()
                self._head.start()
                print("[quest_recorder] Head tracker started (calibrates 2.5s).")
            except Exception as e:
                print(f"[quest_recorder] Head tracker unavailable: {e}")

    def stop_extra_sources(self):
        for src in (self._mic, self._head):
            if src is not None:
                try:
                    src.stop()
                except Exception:
                    pass

    def open(self):
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._out_file = open(self._output_path, "w", encoding="utf-8")

    def close(self):
        if self._out_file:
            self._out_file.flush()
            self._out_file.close()
            self._out_file = None

    def record(self, weights: list, ts_ms: float):
        vec = weights_to_input_vec(weights)

        # Merge mic prosody.
        # `.latest.to_feature_dict()`, not `get_features()` — the latter does not
        # exist on MicrophoneProcessor and raised AttributeError on every frame.
        if self._mic is not None:
            for name, val in self._mic.latest.to_feature_dict().items():
                idx = INPUT_INDEX.get(name)
                if idx is not None:
                    vec[idx] = float(val)

        # Merge head motion (same fix: HeadMotionTracker exposes `.latest`).
        if self._head is not None:
            head_arr = self._head.latest.to_array()
            for i, name in enumerate(HEAD_MOTION_FEATURES):
                idx = INPUT_INDEX.get(name)
                if idx is not None:
                    vec[idx] = head_arr[i]

        # Delta features
        if self._frame_count > 0:
            p = self._prev_vec
            vec[INPUT_INDEX["EyeOpenessDeltaLeft"]]  = float(np.clip(
                vec[INPUT_INDEX["EyeOpenessLeft"]]  - p[INPUT_INDEX["EyeOpenessLeft"]],  -1.0, 1.0))
            vec[INPUT_INDEX["EyeOpenessDeltaRight"]] = float(np.clip(
                vec[INPUT_INDEX["EyeOpenessRight"]] - p[INPUT_INDEX["EyeOpenessRight"]], -1.0, 1.0))
            vec[INPUT_INDEX["JawOpenDelta"]]         = float(np.clip(
                vec[INPUT_INDEX["JawOpen"]]         - p[INPUT_INDEX["JawOpen"]],         -1.0, 1.0))
        np.copyto(self._prev_vec, vec)

        # Brow labels: Quest Pro gives real AUs; Quest 3 falls back to rule estimates
        if _brow_tracking_active(weights):
            targets    = weights_to_brow_targets(weights)
            has_labels = True
            self._brow_frame_count += 1
        else:
            dummy      = BrowFrame(timestamp_ms=ts_ms, inputs=vec, session_id=self._session_id)
            targets    = self._rule_est.estimate(dummy)
            has_labels = False

        frame = BrowFrame(
            timestamp_ms=ts_ms,
            inputs=vec,
            targets=targets,
            has_labels=has_labels,
            session_id=self._session_id,
        )
        self._out_file.write(json.dumps(frame.to_dict()) + "\n")
        self._frame_count += 1

    @property
    def frame_count(self):       return self._frame_count
    @property
    def brow_frame_count(self):  return self._brow_frame_count
    @property
    def elapsed_sec(self):       return time.monotonic() - self._start_time
    @property
    def output_path(self):       return self._output_path


# ---------------------------------------------------------------------------
# OpenXR recording loop
# ---------------------------------------------------------------------------

def run_recording(recorder: QuestRawRecorder, stop_event: threading.Event):
    # Check runtime supports the face tracking extension
    available = {p.extension_name.decode()
                 for p in xr.enumerate_instance_extension_properties(None)}

    if xr.FB_FACE_TRACKING2_EXTENSION_NAME not in available:
        print(
            f"[quest_recorder] ERROR: {xr.FB_FACE_TRACKING2_EXTENSION_NAME} not available.\n"
            "  Is Meta Quest Link running and set as the active OpenXR runtime?\n"
            "  Is face tracking enabled in Quest privacy settings?"
        )
        return

    ai = xr.ApplicationInfo(
        application_name="BrowSyncRecorder",
        application_version=1,
        engine_name="BrowSync",
        engine_version=1,
        api_version=xr.Version(1, 0, 0),
    )

    # Session strategy: headless (no graphics context) first, D3D11 as fallback
    d3d_device = None
    use_headless = xr.MND_HEADLESS_EXTENSION_NAME in available

    ext_names = [xr.FB_FACE_TRACKING2_EXTENSION_NAME]
    if use_headless:
        ext_names.append(xr.MND_HEADLESS_EXTENSION_NAME)
        print("[quest_recorder] Using XR_MND_headless (no graphics context needed).")
    else:
        ext_names.append(xr.KHR_D3D11_ENABLE_EXTENSION_NAME)
        print("[quest_recorder] XR_MND_headless unavailable; creating minimal D3D11 device.")
        try:
            d3d_device = _create_d3d11_device()
        except RuntimeError as e:
            print(f"[quest_recorder] ERROR: {e}")
            return

    instance = xr.create_instance(xr.InstanceCreateInfo(
        application_info=ai,
        enabled_extension_names=ext_names,
    ))

    try:
        _run_session(recorder, stop_event, instance, d3d_device)
    finally:
        xr.destroy_instance(instance)


def _run_session(recorder, stop_event, instance, d3d_device):
    system_id = xr.get_system(
        instance,
        xr.SystemGetInfo(form_factor=xr.FormFactor.HEAD_MOUNTED_DISPLAY),
    )

    # Build session create info — attach D3D11 binding if not using headless
    if d3d_device is not None:
        binding        = _D3D11GraphicsBinding()
        binding.type   = XR_TYPE_GRAPHICS_BINDING_D3D11_KHR
        binding.next   = None
        binding.device = d3d_device.value
        next_ptr       = ctypes.cast(ctypes.byref(binding), ctypes.c_void_p)
    else:
        next_ptr = None

    session = xr.create_session(instance, xr.SessionCreateInfo(
        system_id=system_id,
        next=next_ptr,
    ))

    # Create face tracker — request both visual and audio sources
    tracker = xr.create_face_tracker2_fb(
        session,
        xr.FaceTrackerCreateInfo2FB(
            face_expression_set=xr.FaceExpressionSet2FB.DEFAULT,
            requested_data_sources=[
                xr.FaceTrackingDataSource2FB.VISUAL,
                xr.FaceTrackingDataSource2FB.AUDIO,
            ],
        ),
    )
    print("[quest_recorder] Face tracker created.")
    print("[quest_recorder] Waiting for session (put on the Quest)...\n")

    session_state   = xr.SessionState.UNKNOWN
    session_running = False
    last_status     = time.monotonic()
    last_count      = 0

    try:
        while not stop_event.is_set():
            # -- Event loop -------------------------------------------------
            try:
                event = xr.poll_event(instance)
                if event.type == xr.StructureType.EVENT_DATA_SESSION_STATE_CHANGED:
                    ev            = ctypes.cast(
                        ctypes.byref(event),
                        ctypes.POINTER(xr.EventDataSessionStateChanged)
                    ).contents
                    session_state = ev.state

                    if session_state == xr.SessionState.READY:
                        xr.begin_session(session, xr.SessionBeginInfo(
                            primary_view_configuration_type=xr.ViewConfigurationType.PRIMARY_STEREO
                        ))
                        session_running = True
                        print("[quest_recorder] Session active. Make expressions!\n")

                    elif session_state in (
                        xr.SessionState.STOPPING,
                        xr.SessionState.LOSS_PENDING,
                        xr.SessionState.EXITING,
                    ):
                        if session_running:
                            xr.end_session(session)
                            session_running = False
                        break

            except xr.exception.EventUnavailableError:
                pass

            # -- Face tracking query ----------------------------------------
            if session_running and session_state >= xr.SessionState.SYNCHRONIZED:
                weights_out = xr.get_face_expression_weights2_fb(
                    tracker,
                    xr.FaceExpressionInfo2FB(time=0),  # 0 = most recent sample
                )

                if weights_out.is_valid:
                    w     = list(weights_out.weights)
                    ts_ms = time.time() * 1000.0
                    recorder.record(w, ts_ms)

            # -- Status line ------------------------------------------------
            now = time.monotonic()
            if now - last_status >= 1.0:
                n           = recorder.frame_count
                rate        = n - last_count
                last_count  = n
                last_status = now
                brow_pct    = (recorder.brow_frame_count / max(n, 1)) * 100
                print(
                    f"\r[quest_recorder] {recorder.elapsed_sec:5.0f}s | "
                    f"{n:6d} frames | {rate:3d}/s | "
                    f"brow labels: {brow_pct:.0f}%    ",
                    end="", flush=True,
                )

            time.sleep(1.0 / 90.0)

    finally:
        xr.destroy_face_tracker2_fb(tracker)
        if session_running:
            try:
                xr.end_session(session)
            except Exception:
                pass
        xr.destroy_session(session)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Record raw Quest face tracking via OpenXR (bypasses VRCFT completely)"
    )
    parser.add_argument("--subject", type=str, default="",
                        help="Subject name tag for the session filename")
    parser.add_argument("--output",  type=Path, default=Path("data/sessions/train"),
                        help="Output directory (default: data/sessions/train)")
    parser.add_argument("--val",     action="store_true",
                        help="Save to val set instead of train")
    parser.add_argument("--no_mic",  action="store_true", help="Skip microphone")
    parser.add_argument("--no_head", action="store_true", help="Skip head tracker")
    args = parser.parse_args()

    out_dir     = Path("data/sessions/val") if args.val else args.output
    subject_tag = f"_{args.subject}" if args.subject else ""
    session_id  = f"quest_raw{subject_tag}_{uuid.uuid4().hex[:12]}"
    out_path    = out_dir / f"{session_id}.jsonl"

    recorder = QuestRawRecorder(
        output_path=out_path,
        session_id=session_id,
        use_mic=not args.no_mic,
        use_head=not args.no_head,
    )

    print(f"[quest_recorder] Session: {session_id}")
    recorder.start_extra_sources()
    recorder.open()

    stop_event    = threading.Event()
    record_thread = threading.Thread(
        target=run_recording, args=(recorder, stop_event), daemon=True
    )
    record_thread.start()

    try:
        record_thread.join()
    except KeyboardInterrupt:
        stop_event.set()
        record_thread.join(timeout=3.0)
    finally:
        recorder.stop_extra_sources()
        recorder.close()
        n       = recorder.frame_count
        labeled = recorder.brow_frame_count
        secs    = recorder.elapsed_sec
        print(f"\n[quest_recorder] Saved {n} frames ({secs:.0f}s) -> {out_path}")
        if labeled > 0:
            print(f"[quest_recorder] {labeled}/{n} frames have Quest Pro brow labels.")
        else:
            print("[quest_recorder] No brow labels — Quest 3 or brow tracking disabled.")
        if n < 200:
            print("[quest_recorder] Short session — aim for at least 30s.")
        else:
            print("[quest_recorder] Done. Run: python training/train.py")


if __name__ == "__main__":
    main()
