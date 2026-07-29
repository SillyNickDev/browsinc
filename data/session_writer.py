"""
BrowSync — Session writer.

Single place where a recording session becomes a .jsonl file on disk. Used both
by the standalone recorder (data/record_session.py) and by the in-server
recording tee, so there is exactly one definition of what a recorded frame
looks like.

Durability: frames are flushed every FLUSH_INTERVAL_FRAMES. The previous
recorder only flushed when the file was closed on a clean Ctrl+C, so any crash
— or closing the terminal — lost the entire session.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from data.schema import (
    BrowFrame, NUM_INPUTS, NUM_BROW_OUTPUTS,
    LABEL_SOURCE_RULE,
)

# ~1s of frames at 90fps. Small enough that a crash costs almost nothing,
# large enough that we are not issuing a syscall per frame.
FLUSH_INTERVAL_FRAMES = 90


@dataclass
class SessionSummary:
    """Result of a completed recording."""
    path:        Path
    session_id:  str
    frame_count: int
    duration_s:  float
    sources:     dict = field(default_factory=dict)

    @property
    def is_useful(self) -> bool:
        """Sessions shorter than ~3s are not worth keeping or uploading."""
        return self.frame_count >= 270


class SessionWriter:
    """
    Thread-safe JSONL writer for recorded sessions.

    write() is called from the engine's 90fps thread, so it must not block on
    anything slow. Serialisation is cheap and the flush is amortised.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._file = None
        self._path: Optional[Path] = None
        self._session_id: str = ""
        self._frame_count: int = 0
        self._since_flush: int = 0
        self._start_time: float = 0.0
        self._sources: dict = {}

    # -- State ---------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._file is not None

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self._start_time if self.is_recording else 0.0

    @property
    def path(self) -> Optional[Path]:
        return self._path

    @property
    def session_id(self) -> str:
        return self._session_id

    # -- Lifecycle -----------------------------------------------------------

    def start(self, path: Path, session_id: str, sources: dict | None = None) -> None:
        """Open `path` for writing. Raises if a recording is already running."""
        with self._lock:
            if self._file is not None:
                raise RuntimeError("SessionWriter is already recording")
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file        = open(path, "w", encoding="utf-8")
            self._path        = path
            self._session_id  = session_id
            self._frame_count = 0
            self._since_flush = 0
            self._start_time  = time.monotonic()
            self._sources     = dict(sources or {})

    def write(
        self,
        inputs: np.ndarray,
        timestamp_ms: float,
        targets: Optional[np.ndarray] = None,
        has_labels: bool = False,
        label_source: str = LABEL_SOURCE_RULE,
    ) -> bool:
        """
        Append one frame. Returns False if not recording or the frame is
        malformed — a bad frame is skipped rather than allowed to corrupt the
        session or raise into the caller's 90fps loop.
        """
        if inputs is None or inputs.shape != (NUM_INPUTS,):
            return False
        if not np.all(np.isfinite(inputs)):
            return False

        if targets is None:
            targets = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)

        frame = BrowFrame(
            timestamp_ms=timestamp_ms,
            inputs=np.asarray(inputs, dtype=np.float32),
            targets=np.asarray(targets, dtype=np.float32),
            has_labels=has_labels,
            session_id=self._session_id,
            label_source=label_source,
        )
        line = json.dumps(frame.to_dict())

        with self._lock:
            if self._file is None:
                return False
            self._file.write(line + "\n")
            self._frame_count += 1
            self._since_flush += 1
            if self._since_flush >= FLUSH_INTERVAL_FRAMES:
                self._file.flush()
                self._since_flush = 0
        return True

    def stop(self) -> Optional[SessionSummary]:
        """Close the file and return a summary. Returns None if not recording."""
        with self._lock:
            if self._file is None:
                return None
            self._file.flush()
            self._file.close()
            summary = SessionSummary(
                path=self._path,
                session_id=self._session_id,
                frame_count=self._frame_count,
                duration_s=time.monotonic() - self._start_time,
                sources=dict(self._sources),
            )
            self._file = None
            self._path = None
            return summary

    def abort(self) -> None:
        """Close and delete the partial file (used when a session is discarded)."""
        with self._lock:
            if self._file is None:
                return
            path = self._path
            self._file.close()
            self._file = None
            self._path = None
        try:
            if path is not None:
                path.unlink(missing_ok=True)
        except OSError:
            pass
