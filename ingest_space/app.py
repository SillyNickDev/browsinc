"""
BrowSync donation ingest endpoint.

Runs as a Hugging Face Space. Accepts consented session recordings from
BrowSync clients, validates them, and commits them to the training dataset.

The Hugging Face write token lives here as a Space secret and is never sent to
clients. That is the reason this service exists: a token shipped inside the
desktop app could be extracted and used to rewrite or delete the dataset.

This endpoint is public and unauthenticated, so every request is treated as
hostile until it passes validation. Nothing reaches the dataset until it does.

Environment:
    HF_TOKEN        write token for DATASET_REPO      (required, Space secret)
    DATASET_REPO    e.g. "NickDoberman/BrowSyncDonationSet"
    MAX_MB          per-request ceiling, default 25
    DAILY_QUOTA     max accepted sessions per IP per day, default 50
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import time
import uuid
from collections import defaultdict, deque
from threading import Lock

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("browsync.ingest")

# ---------------------------------------------------------------------------
# Schema constants — must match data/schema.py in the BrowSync repo.
# Duplicated deliberately: the Space is deployed independently and must not
# depend on the desktop codebase being importable.
# ---------------------------------------------------------------------------

NUM_INPUTS = 52
NUM_BROW_OUTPUTS = 8

# Feature indices that are bipolar [-1, 1]; everything else is [0, 1].
#
# Mirrors data/schema.py SIGNED_FEATURES. Regenerate with:
#   python -c "from data.schema import SIGNED_FEATURES, INPUT_INDEX; \
#              print(sorted(INPUT_INDEX[n] for n in SIGNED_FEATURES))"
#
# tests/test_ingest_schema_sync.py asserts this stays in sync with the schema —
# if it drifts, the endpoint starts rejecting valid data (or accepting invalid
# data) for the features that moved.
SIGNED_INDICES = frozenset({
    8, 9, 10, 11,             # GazeVertical/Horizontal L/R
    28,                       # PitchDelta
    30,                       # EnergyDelta
    33,                       # EmotionValence
    36, 37, 38, 39, 40,       # EyeOpeness/JawOpen deltas, PitchDelta2, EnergyDelta2
    41, 42, 43, 44, 45,       # HeadPitch/Roll/Yaw/Y/Z
    46, 47, 48, 49,           # Head angular + Y velocity
    50, 51,                   # HeadPitchAccel, HeadYAccel
})

# Consent versions this endpoint will accept. Remove old entries once a
# disclosure is retired so stale clients stop being able to upload under it.
ACCEPTED_CONSENT_VERSIONS = {"1"}

DATASET_REPO = os.environ.get("DATASET_REPO", "NickDoberman/BrowSyncDonationSet")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
MAX_BYTES    = int(float(os.environ.get("MAX_MB", "25")) * 1024 * 1024)
MAX_FRAMES   = 200_000
MIN_FRAMES   = 270          # ~3s at 90fps; shorter is not worth storing
DAILY_QUOTA  = int(os.environ.get("DAILY_QUOTA", "50"))
# Validate and acknowledge uploads without committing them. Use this to verify a
# fresh Space deployment before attaching the write token.
DRY_RUN      = os.environ.get("DRY_RUN", "").lower() in ("1", "true", "yes")
RATE_WINDOW_S = int(os.environ.get("RATE_WINDOW_S", "60"))
# Requests per IP per window. Configurable so it can be tuned in production and
# raised when running the validation suite locally.
RATE_MAX      = int(os.environ.get("RATE_MAX", "6"))

app = FastAPI(title="BrowSync Donation Ingest", version="1.0")

_rate: dict[str, deque] = defaultdict(deque)
_quota: dict[str, list] = defaultdict(lambda: [0.0, 0])   # [day_epoch, count]
_lock = Lock()


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

def _client_ip(request: Request) -> str:
    # Spaces sit behind a proxy, so the socket peer is always the proxy.
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_limits(ip: str) -> None:
    now = time.time()
    day = math.floor(now / 86400)
    with _lock:
        window = _rate[ip]
        while window and now - window[0] > RATE_WINDOW_S:
            window.popleft()
        if len(window) >= RATE_MAX:
            raise HTTPException(429, "Too many requests. Slow down.")
        window.append(now)

        entry = _quota[ip]
        if entry[0] != day:
            entry[0], entry[1] = day, 0
        if entry[1] >= DAILY_QUOTA:
            raise HTTPException(429, "Daily donation quota reached for this client.")


def _count_accepted(ip: str) -> None:
    with _lock:
        _quota[ip][1] += 1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_metadata(raw: str) -> dict:
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(400, "X-BrowSync-Meta is not valid JSON")
    if not isinstance(meta, dict):
        raise HTTPException(400, "X-BrowSync-Meta must be a JSON object")

    consent = str(meta.get("consent_version", ""))
    if consent not in ACCEPTED_CONSENT_VERSIONS:
        # No consent version means we cannot show what the user agreed to.
        raise HTTPException(403, f"Unrecognised or missing consent_version: {consent!r}")

    frames = meta.get("frame_count")
    if not isinstance(frames, int) or not (MIN_FRAMES <= frames <= MAX_FRAMES):
        raise HTTPException(
            400, f"frame_count must be an integer in [{MIN_FRAMES}, {MAX_FRAMES}]"
        )
    return meta


def _validate_session(body: bytes) -> tuple[int, bool]:
    """
    Parse and check every frame. Returns (frame_count, any_labelled).

    Checked per frame: exact vector lengths, all values finite, and every value
    inside its declared range. A single bad frame rejects the whole session —
    partial acceptance would put silently corrupt data into the dataset, which
    is far more expensive to discover later than a rejected upload is now.
    """
    try:
        text = gzip.decompress(body).decode("utf-8")
    except (OSError, EOFError, gzip.BadGzipFile):
        raise HTTPException(400, "Body must be gzip-compressed")
    except UnicodeDecodeError:
        raise HTTPException(400, "Body must be UTF-8 JSONL after decompression")

    count = 0
    any_labelled = False

    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if count > MAX_FRAMES:
            raise HTTPException(413, f"Session exceeds {MAX_FRAMES} frames")

        try:
            frame = json.loads(line)
        except json.JSONDecodeError:
            raise HTTPException(400, f"Line {lineno}: not valid JSON")
        if not isinstance(frame, dict):
            raise HTTPException(400, f"Line {lineno}: frame must be an object")

        inputs = frame.get("inputs")
        if not isinstance(inputs, list) or len(inputs) != NUM_INPUTS:
            raise HTTPException(400, f"Line {lineno}: inputs must have {NUM_INPUTS} values")

        for i, v in enumerate(inputs):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise HTTPException(400, f"Line {lineno}: inputs[{i}] is not numeric")
            if not math.isfinite(v):
                raise HTTPException(400, f"Line {lineno}: inputs[{i}] is not finite")
            lo = -1.0 if i in SIGNED_INDICES else 0.0
            # Small tolerance for float round-trip through JSON.
            if not (lo - 1e-4) <= v <= (1.0 + 1e-4):
                raise HTTPException(
                    400, f"Line {lineno}: inputs[{i}]={v} outside [{lo}, 1.0]"
                )

        targets = frame.get("targets")
        if not isinstance(targets, list) or len(targets) != NUM_BROW_OUTPUTS:
            raise HTTPException(400, f"Line {lineno}: targets must have {NUM_BROW_OUTPUTS} values")
        for i, v in enumerate(targets):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise HTTPException(400, f"Line {lineno}: targets[{i}] is not numeric")
            if not math.isfinite(v) or not (-1e-4 <= v <= 1.0 + 1e-4):
                raise HTTPException(400, f"Line {lineno}: targets[{i}]={v} outside [0, 1]")

        if frame.get("has_labels"):
            any_labelled = True
        count += 1

    if count < MIN_FRAMES:
        raise HTTPException(400, f"Session too short: {count} frames (minimum {MIN_FRAMES})")

    return count, any_labelled


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "dataset": DATASET_REPO,
        "accepted_consent_versions": sorted(ACCEPTED_CONSENT_VERSIONS),
        "token_configured": bool(HF_TOKEN),
        "dry_run": DRY_RUN,
        "limits": {
            "max_mb": MAX_BYTES // (1024 * 1024),
            "min_frames": MIN_FRAMES,
            "max_frames": MAX_FRAMES,
            "daily_quota_per_ip": DAILY_QUOTA,
        },
    }


@app.post("/donate")
async def donate(request: Request, x_browsync_meta: str = Header(default="")):
    ip = _client_ip(request)
    _check_limits(ip)

    if not x_browsync_meta:
        raise HTTPException(400, "Missing X-BrowSync-Meta header")

    meta = _validate_metadata(x_browsync_meta)

    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(413, f"Payload exceeds {MAX_BYTES // (1024*1024)} MB")
    if not body:
        raise HTTPException(400, "Empty body")

    frames, any_labelled = _validate_session(body)

    # Only trust the frame count we counted ourselves.
    if abs(frames - int(meta["frame_count"])) > 1:
        raise HTTPException(
            400,
            f"frame_count mismatch: header says {meta['frame_count']}, body has {frames}",
        )

    if DRY_RUN:
        # Validate and acknowledge without committing. Lets a deployment be
        # verified end-to-end before the write token is attached.
        _count_accepted(ip)
        log.info(f"DRY_RUN: validated {frames} frames from {ip} (not stored)")
        return JSONResponse({
            "status":  "accepted",
            "frames":  frames,
            "dry_run": True,
            "message": f"Validated {frames:,} frames (dry run — nothing stored).",
        })

    if not HF_TOKEN:
        log.error("HF_TOKEN is not configured; refusing to accept donations.")
        raise HTTPException(503, "Ingest endpoint is not configured to store data yet.")

    # Server-assigned name. A client-supplied path could otherwise be used to
    # overwrite an existing file in the dataset.
    name = f"sessions/{time.strftime('%Y-%m')}/{uuid.uuid4().hex}.jsonl.gz"

    try:
        from huggingface_hub import HfApi
        HfApi(token=HF_TOKEN).upload_file(
            path_or_fileobj=body,          # store gzipped as received
            path_in_repo=name,
            repo_id=DATASET_REPO,
            repo_type="dataset",
            commit_message=(
                f"donation: {frames} frames, consent v{meta['consent_version']}, "
                f"labelled={any_labelled}"
            ),
        )
    except Exception as e:
        log.exception("Dataset commit failed")
        # Do not leak repo internals or token state to the caller.
        raise HTTPException(502, "Could not store the session. Please try again later.")

    _count_accepted(ip)
    log.info(f"Accepted {frames} frames from {ip} -> {name}")

    return JSONResponse({
        "status":  "accepted",
        "frames":  frames,
        "message": f"Thank you — {frames:,} frames accepted.",
    })
