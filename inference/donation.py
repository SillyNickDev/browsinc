"""
BrowSync — Donation client.

Uploads consented session recordings to the BrowSync ingest endpoint, which
commits them to the public training dataset.

The ingest endpoint holds the Hugging Face write token server-side. This client
never sees a token, which is the whole point: a token shipped to end users can
be extracted and used to overwrite or delete the dataset.

Failure handling: a session that cannot be uploaded stays on disk and is retried
on the next launch. Recording data is expensive to produce, so nothing is
deleted because the network was down.
"""

from __future__ import annotations

import gzip
import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from browsync_version import BROWSYNC_VERSION
from data.schema import NUM_INPUTS, NUM_BROW_OUTPUTS
from inference.consent import ConsentState, load_ingest_url

log = logging.getLogger("browsync.donation")

UPLOAD_TIMEOUT_S = 60
MAX_ATTEMPTS = 3
# Sessions above this are almost certainly a runaway recording; the server
# rejects them too, so fail locally rather than burn the user's upstream.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# Marker suffix for sessions already accepted by the server. Renaming rather
# than deleting means a failed dataset commit is still recoverable locally, and
# it is what stops the same session being uploaded on every launch.
UPLOADED_SUFFIX = ".uploaded.jsonl"


@dataclass
class UploadResult:
    path: Path
    ok: bool
    message: str
    frames: int = 0


class DonationClient:
    """Uploads recorded sessions to the ingest endpoint."""

    def __init__(self, ingest_url: Optional[str] = None, config_path: Path = Path("config.json")):
        self._config_path = config_path
        self._ingest_url = ingest_url or load_ingest_url(config_path)

    @property
    def is_configured(self) -> bool:
        return bool(self._ingest_url)

    # -- Metadata ------------------------------------------------------------

    @staticmethod
    def _build_metadata(path: Path, consent: ConsentState) -> Optional[dict]:
        """
        Summarise a session for the server.

        Deliberately contains no free-text and nothing identifying. In
        particular the local filename may carry a --subject tag, so only the
        session_id recorded INSIDE the file is used.
        """
        frames = 0
        session_id = ""
        label_source = ""
        has_labels = False

        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if frames == 0:
                        first = json.loads(line)
                        session_id   = str(first.get("session_id", ""))
                        label_source = str(first.get("label_source", ""))
                        has_labels   = bool(first.get("has_labels", False))
                    frames += 1
        except (OSError, json.JSONDecodeError) as e:
            log.warning(f"[Donation] Cannot read {path.name}: {e}")
            return None

        if frames == 0:
            return None

        return {
            "session_id":       session_id,
            "consent_version":  consent.version,
            "browsync_version": BROWSYNC_VERSION,
            "frame_count":      frames,
            "num_inputs":       NUM_INPUTS,
            "num_outputs":      NUM_BROW_OUTPUTS,
            "has_labels":       has_labels,
            "label_source":     label_source,
        }

    # -- Upload --------------------------------------------------------------

    def upload(self, path: Path, consent: Optional[ConsentState] = None) -> UploadResult:
        """Upload one session file. Never raises."""
        consent = consent or ConsentState.load(self._config_path)

        # The gate. Checked here, immediately before any network call, rather
        # than only at the UI layer.
        if not consent.allows_upload:
            return UploadResult(path, False, "consent not granted — nothing uploaded")

        if not self.is_configured:
            return UploadResult(path, False, "no ingest_url configured in config.json")

        if not path.exists():
            return UploadResult(path, False, "file no longer exists")

        meta = self._build_metadata(path, consent)
        if meta is None:
            return UploadResult(path, False, "empty or unreadable session")

        try:
            raw = path.read_bytes()
        except OSError as e:
            return UploadResult(path, False, f"read failed: {e}")

        body = gzip.compress(raw)
        if len(body) > MAX_UPLOAD_BYTES:
            return UploadResult(
                path, False,
                f"session too large ({len(body) / 1e6:.1f} MB compressed)",
            )

        last_err = "unknown error"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                req = urllib.request.Request(
                    self._ingest_url.rstrip("/") + "/donate",
                    data=body,
                    method="POST",
                    headers={
                        "Content-Type":     "application/octet-stream",
                        "Content-Encoding": "gzip",
                        "X-BrowSync-Meta":  json.dumps(meta),
                        "User-Agent":       f"BrowSync/{BROWSYNC_VERSION}",
                    },
                )
                with urllib.request.urlopen(req, timeout=UPLOAD_TIMEOUT_S) as resp:
                    payload = json.loads(resp.read().decode("utf-8") or "{}")
                    marked = self._mark_uploaded(path)
                    return UploadResult(
                        marked, True,
                        payload.get("message", "uploaded"),
                        meta["frame_count"],
                    )

            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8")[:300]
                except Exception:
                    pass
                last_err = f"HTTP {e.code}: {detail or e.reason}"
                # 4xx means the server rejected the content itself. Retrying an
                # identical payload cannot succeed, so stop immediately.
                if 400 <= e.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = f"network error: {e}"
            except json.JSONDecodeError:
                last_err = "malformed response from ingest endpoint"

            if attempt < MAX_ATTEMPTS:
                log.info(f"[Donation] Attempt {attempt} failed ({last_err}); retrying")

        return UploadResult(path, False, last_err)

    def upload_pending(self, directory: Path, consent: Optional[ConsentState] = None) -> list:
        """Upload every not-yet-uploaded session in `directory`."""
        consent = consent or ConsentState.load(self._config_path)
        if not consent.allows_upload:
            return []
        return [self.upload(p, consent) for p in self.pending_sessions(directory)]

    @staticmethod
    def pending_sessions(directory: Path) -> Iterable[Path]:
        """Session files that have not been accepted by the server yet."""
        if not directory.exists():
            return []
        return sorted(
            p for p in directory.glob("*.jsonl")
            if not p.name.endswith(UPLOADED_SUFFIX)
        )

    @staticmethod
    def _mark_uploaded(path: Path) -> Path:
        """Rename so the session is never uploaded twice."""
        target = path.with_name(path.name[: -len(".jsonl")] + UPLOADED_SUFFIX)
        try:
            path.replace(target)
            return target
        except OSError as e:
            log.warning(f"[Donation] Uploaded but could not rename {path.name}: {e}")
            return path
