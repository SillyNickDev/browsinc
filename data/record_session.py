"""
BrowSync — Live session recorder.

Acts as the WebSocket server on port 7720 while recording.
Start this INSTEAD of the inference server during a recording session.
The C# VRCFT module connects as normal and sends eye/face data.

What gets captured:
  - Eye + lower-face features from the VRCFT module (27 features)
  - Microphone prosody features via MicrophoneProcessor (optional)
  - Head motion via OpenVR / SteamVR (optional)
  - Temporal delta features (computed per-frame)

Sessions are saved as unlabelled .jsonl files.  The training pipeline
uses the rule estimator to generate pseudo-labels at training time.

Usage:
    python data/record_session.py
    python data/record_session.py --subject alice
    python data/record_session.py --output data/sessions/donated/
    python data/record_session.py --no_mic          # skip microphone
    python data/record_session.py --no_head         # skip OpenVR (SteamVR not running)
    python data/record_session.py --port 7721       # alternate port
    python data/record_session.py --val             # save to val set instead of train

Press Ctrl+C to stop and save the session.
"""

import argparse
import asyncio
import json
import sys
import time
import threading
import uuid
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.schema import (
    BrowFrame, INPUT_INDEX, NUM_INPUTS,
    BROW_OUTPUTS, HEAD_MOTION_FEATURES,
)
from data.session_writer import SessionWriter
from ws_server.server import assemble_inputs, inject_frame_deltas


# ---------------------------------------------------------------------------
# Dummy brow response — keeps the C# module connected during recording
# ---------------------------------------------------------------------------

def _brow_response(ts_ms: float, mic_active: bool, head_active: bool) -> str:
    return json.dumps({
        "type":         "brow",
        "ts":           ts_ms,
        "outputs":      {name: 0.0 for name in BROW_OUTPUTS},
        "mode":         "recording",
        "head_tracking": head_active,
        "mic_active":   mic_active,
    })


# ---------------------------------------------------------------------------
# Session recorder
# ---------------------------------------------------------------------------

class SessionRecorder:
    """
    Merges data from all sources and writes BrowFrame JSONL to disk.
    Frame writes are driven by the C# module's push rate (~90fps).
    """

    def __init__(
        self,
        output_path: Path,
        session_id: str,
        use_mic: bool = True,
        use_head: bool = True,
    ):
        self._output_path = output_path
        self._session_id  = session_id

        self._mic:  object = None
        self._head: object = None

        self._prev_inputs: np.ndarray = np.zeros(NUM_INPUTS, dtype=np.float32)
        self._frame_count: int   = 0
        self._start_time:  float = time.monotonic()
        # SessionWriter flushes periodically. The previous raw file handle only
        # flushed on close, so anything short of a clean Ctrl+C lost the session.
        self._writer             = SessionWriter()

        # Latest VRCFT inputs (written by WS handler thread)
        self._vrcft_inputs: dict  = {}
        self._vrcft_ts:     float = 0.0
        self._vrcft_lock          = threading.Lock()

        self._use_mic  = use_mic
        self._use_head = use_head

    # -- Source lifecycle ----------------------------------------------------

    def start_sources(self):
        if self._use_mic:
            try:
                from inference.microphone import MicrophoneProcessor
                self._mic = MicrophoneProcessor()
                self._mic.start()
                print("[recorder] Microphone started.")
            except Exception as e:
                print(f"[recorder] Microphone unavailable: {e}")

        if self._use_head:
            try:
                from inference.head_motion import HeadMotionTracker
                self._head = HeadMotionTracker()
                self._head.start()
                print("[recorder] Head tracker started (calibrates for 2.5s).")
            except Exception as e:
                print(f"[recorder] Head tracker unavailable: {e}")

    def stop_sources(self):
        for src in (self._mic, self._head):
            if src is not None:
                try:
                    src.stop()
                except Exception:
                    pass

    # -- File lifecycle ------------------------------------------------------

    def open(self):
        self._writer.start(self._output_path, self._session_id)

    def close(self):
        self._writer.stop()

    # -- Frame handling ------------------------------------------------------

    def accept_vrcft(self, inputs_dict: dict, ts_ms: float):
        with self._vrcft_lock:
            self._vrcft_inputs = inputs_dict
            self._vrcft_ts     = ts_ms

    def record_frame(self, ts_ms: float) -> bool:
        """
        Assemble one 52-feature frame and write it to the JSONL file.
        Returns True if the frame was written.
        """
        with self._vrcft_lock:
            vrcft_snap = dict(self._vrcft_inputs)

        # Skip if no VRCFT data has arrived yet at all
        if not vrcft_snap and self._frame_count == 0:
            return False

        # MicrophoneProcessor / HeadMotionTracker expose `.latest`, not
        # `get_features()`. The old calls raised AttributeError on every single
        # frame; the exception escaped the WebSocket handler (which only caught
        # ConnectionClosedError) and killed the client connection, so the
        # recorder captured nothing at all unless run with --no_mic --no_head.
        prosody_dict = self._mic.latest.to_feature_dict() if self._mic is not None else {}
        head_array   = (self._head.latest.to_array() if self._head is not None
                        else np.zeros(len(HEAD_MOTION_FEATURES), dtype=np.float32))

        vec = assemble_inputs(vrcft_snap, prosody_dict, head_array)

        # Delta features. Uses the server's own helper so recorded sessions and
        # live inference agree exactly — including PitchDelta2 / EnergyDelta2,
        # which nothing here used to populate despite the comment claiming the
        # mic supplied them.
        if self._frame_count > 0:
            inject_frame_deltas(vec, self._prev_inputs)

        np.copyto(self._prev_inputs, vec)

        self._writer.write(vec, timestamp_ms=ts_ms)
        self._frame_count += 1
        return True

    # -- Status accessors (for status printer) --------------------------------

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self._start_time

    @property
    def mic_active(self) -> bool:
        return self._mic is not None

    @property
    def head_active(self) -> bool:
        return self._head is not None

    @property
    def output_path(self) -> Path:
        return self._output_path

    @property
    def session_id(self) -> str:
        return self._session_id


# ---------------------------------------------------------------------------
# WebSocket server
# ---------------------------------------------------------------------------

async def _serve(recorder: SessionRecorder, port: int):
    clients: set = set()

    async def handle(ws):
        clients.add(ws)
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                t = msg.get("type", "")

                if t == "frame":
                    ts_ms = float(msg.get("ts", time.time() * 1000))
                    recorder.accept_vrcft(msg.get("inputs", {}), ts_ms)
                    # A failure on one frame must not tear down the session.
                    # This is exactly how the get_features() bug went unnoticed:
                    # the AttributeError propagated out of the message loop, past
                    # a handler that only caught ConnectionClosedError, and
                    # silently dropped the client on the very first frame.
                    try:
                        recorder.record_frame(ts_ms)
                    except Exception as e:
                        print(f"\n[recorder] Frame dropped: {type(e).__name__}: {e}")
                    try:
                        await ws.send(_brow_response(
                            ts_ms, recorder.mic_active, recorder.head_active
                        ))
                    except Exception:
                        pass

                elif t == "ping":
                    try:
                        await ws.send(json.dumps({"type": "pong", "ts": time.time() * 1000}))
                    except Exception:
                        pass

        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as e:
            print(f"\n[recorder] Client handler error: {type(e).__name__}: {e}")
        finally:
            clients.discard(ws)

    async def status_loop():
        last = 0
        while True:
            await asyncio.sleep(1.0)
            n       = recorder.frame_count
            elapsed = recorder.elapsed_sec
            rate    = n - last
            last    = n
            sources = [s for s, ok in [("mic", recorder.mic_active), ("head", recorder.head_active)] if ok]
            src_str = "+".join(["face"] + sources)
            print(
                f"\r[recorder] {elapsed:5.0f}s | {n:6d} frames | "
                f"{rate:3d}/s | clients:{len(clients)} | {src_str}    ",
                end="", flush=True,
            )

    async with websockets.serve(handle, "localhost", port):
        print(f"[recorder] Listening on ws://localhost:{port}")
        print("[recorder] Launch VRCFT with the BrowSync module to begin.")
        print("[recorder] Make natural expressions — look around, raise brows, smile, frown.")
        print("[recorder] Press Ctrl+C when done.\n")

        status_task = asyncio.create_task(status_loop())
        try:
            await asyncio.Future()   # run until cancelled
        finally:
            status_task.cancel()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Record a BrowSync training session from live VRCFT face tracking"
    )
    parser.add_argument("--subject", type=str,  default="",
                        help="Subject name (used in session filename)")
    parser.add_argument("--output",  type=Path, default=Path("data/sessions/train"),
                        help="Output directory (default: data/sessions/train)")
    parser.add_argument("--val",     action="store_true",
                        help="Save to val set instead of train")
    parser.add_argument("--port",    type=int,  default=7720)
    parser.add_argument("--no_mic",  action="store_true", help="Skip microphone")
    parser.add_argument("--no_head", action="store_true", help="Skip OpenVR head tracker")
    args = parser.parse_args()

    out_dir     = Path("data/sessions/val") if args.val else args.output
    subject_tag = f"_{args.subject}" if args.subject else ""
    session_id  = f"recorded{subject_tag}_{uuid.uuid4().hex[:12]}"
    out_path    = out_dir / f"{session_id}.jsonl"

    recorder = SessionRecorder(
        output_path=out_path,
        session_id=session_id,
        use_mic=not args.no_mic,
        use_head=not args.no_head,
    )

    print(f"[recorder] Session: {session_id}")
    recorder.start_sources()
    recorder.open()

    try:
        asyncio.run(_serve(recorder, args.port))
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop_sources()
        recorder.close()
        n     = recorder.frame_count
        secs  = recorder.elapsed_sec
        print(f"\n[recorder] Saved {n} frames ({secs:.0f}s) -> {out_path}")
        if n < 200:
            print("[recorder] Warning: short session (<200 frames). Aim for at least 30s.")
        else:
            print("[recorder] Done. Run  python training/train.py  to incorporate this session.")


if __name__ == "__main__":
    main()
