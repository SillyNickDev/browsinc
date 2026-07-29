"""
BrowSync — Raw face tracking data converter.

Converts "raw" recording files into BrowSync training sessions (.jsonl).

Supported input formats:
  1. WebSocket frame log (.jsonl) — newline-delimited JSON, one message per line.
     Each line is a dict with at least {"inputs": {feature_name: value, ...}}.
     This is what you get if you log the messages the C# module sends to the server.

     Example line:
       {"type": "frame", "ts": 123456.7, "inputs": {"EyeOpenessLeft": 0.85, ...}}

  2. Simple feature CSV (.csv) — one column per feature, one row per frame.
     Column names must match schema.py feature names (case-sensitive).
     A "timestamp_ms" column is optional; if absent, frame index * (1000/90) is used.

Usage:
    # Convert a raw JSONL log
    python data/convert_raw.py raw_recording.jsonl --subject alice

    # Convert a CSV
    python data/convert_raw.py face_data.csv --subject bob --fps 30

    # Batch convert a directory
    python data/convert_raw.py path/to/raw/ --subject charlie

    # Send to val set
    python data/convert_raw.py raw.jsonl --val
"""

import argparse
import csv
import json
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.schema import (
    BrowFrame, INPUT_INDEX, NUM_INPUTS, ALL_INPUT_FEATURES,
)
from inference.rules import RuleBasedEstimator


# ---------------------------------------------------------------------------
# JSONL input (WebSocket frame log)
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    """
    Load a raw JSONL frame log.
    Accepts either the full WebSocket message format or a bare inputs dict.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  [warn] line {lineno}: JSON parse error ({e}), skipping")
                continue

            # Accept {"inputs": {...}} directly or {"type": "frame", "inputs": {...}}
            if "inputs" not in obj:
                continue

            rows.append({
                "ts_ms":  float(obj.get("ts", lineno * (1000.0 / 90.0))),
                "inputs": obj["inputs"],
            })
    return rows


def _vec_from_dict(inputs_dict: dict) -> np.ndarray:
    """Map a {feature_name: value} dict to a full 52-element input vector."""
    vec = np.zeros(NUM_INPUTS, dtype=np.float32)
    for name, val in inputs_dict.items():
        idx = INPUT_INDEX.get(name)
        if idx is not None:
            vec[idx] = float(val)
    return vec


# ---------------------------------------------------------------------------
# CSV input
# ---------------------------------------------------------------------------

def _load_csv(path: Path, fps: float = 90.0) -> list[dict]:
    """
    Load a feature CSV.  Column names must match ALL_INPUT_FEATURES exactly.
    Unknown columns are silently ignored (useful for extra metadata columns).
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            ts_ms = float(row.get("timestamp_ms", i * (1000.0 / fps)))
            inputs = {}
            for name in ALL_INPUT_FEATURES:
                if name in row:
                    try:
                        inputs[name] = float(row[name])
                    except ValueError:
                        inputs[name] = 0.0
            rows.append({"ts_ms": ts_ms, "inputs": inputs})
    return rows


# ---------------------------------------------------------------------------
# Delta feature injection
# ---------------------------------------------------------------------------

def _inject_deltas(vecs: list[np.ndarray]):
    """Compute and inject frame-to-frame delta features in-place."""
    for i in range(1, len(vecs)):
        p = vecs[i - 1]
        v = vecs[i]
        v[INPUT_INDEX["EyeOpenessDeltaLeft"]]  = float(np.clip(
            v[INPUT_INDEX["EyeOpenessLeft"]]  - p[INPUT_INDEX["EyeOpenessLeft"]],  -1.0, 1.0))
        v[INPUT_INDEX["EyeOpenessDeltaRight"]] = float(np.clip(
            v[INPUT_INDEX["EyeOpenessRight"]] - p[INPUT_INDEX["EyeOpenessRight"]], -1.0, 1.0))
        v[INPUT_INDEX["JawOpenDelta"]]         = float(np.clip(
            v[INPUT_INDEX["JawOpen"]]         - p[INPUT_INDEX["JawOpen"]],         -1.0, 1.0))
        # PitchDelta2 / EnergyDelta2: only present if the raw data already had them
        # (e.g., from a recorder that ran MicrophoneProcessor).  Leave as-is.


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def convert_file(
    src: Path,
    out_dir: Path,
    subject_id: str = "",
    fps: float = 90.0,
    min_frames: int = 100,
) -> Path | None:
    """
    Convert one raw recording to a BrowFrame JSONL session.
    Returns the output path on success, None if skipped.
    """
    ext = src.suffix.lower()
    if ext in (".jsonl", ".json", ".ndjson"):
        raw_rows = _load_jsonl(src)
    elif ext == ".csv":
        raw_rows = _load_csv(src, fps=fps)
    else:
        print(f"  [skip] {src.name}: unsupported extension (use .jsonl or .csv)")
        return None

    if len(raw_rows) < min_frames:
        print(f"  [skip] {src.name}: only {len(raw_rows)} frames (min {min_frames})")
        return None

    # Build feature vectors
    vecs = [_vec_from_dict(r["inputs"]) for r in raw_rows]
    _inject_deltas(vecs)

    # Rule-based pseudo-labels. deterministic=True disables the estimator's
    # time-accumulating procedural noise: without it, targets carry a moving
    # sine offset that training cannot learn, and which becomes the dominant
    # signal in the residual objective.
    rule_est = RuleBasedEstimator(deterministic=True)

    subject_tag = f"_{subject_id}" if subject_id else ""
    session_id  = f"converted{subject_tag}_{uuid.uuid4().hex[:8]}"
    out_path    = out_dir / f"{session_id}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for row, vec in zip(raw_rows, vecs):
            dummy = BrowFrame(
                timestamp_ms=row["ts_ms"],
                inputs=vec,
                has_labels=False,
                session_id=session_id,
            )
            # estimate_baseline() == estimate() + head-motion rules, matching
            # what training and the live server use as the rule base.
            dummy.targets = rule_est.estimate_baseline(dummy)
            f.write(json.dumps(dummy.to_dict()) + "\n")

    print(f"  [ok] {src.name} -> {out_path.name}  ({len(vecs)} frames)")
    return out_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert raw face tracking recordings to BrowSync training sessions"
    )
    parser.add_argument("input", type=Path,
                        help=".jsonl file, .csv file, or directory of either")
    parser.add_argument("--subject", type=str, default="",
                        help="Subject name/ID tag embedded in session filenames")
    parser.add_argument("--output",  type=Path, default=Path("data/sessions/train"),
                        help="Output directory (default: data/sessions/train)")
    parser.add_argument("--val",     action="store_true",
                        help="Save to val set (data/sessions/val)")
    parser.add_argument("--fps",     type=float, default=90.0,
                        help="Frame rate of input data if no timestamp column (default 90)")
    parser.add_argument("--val_split", type=float, default=0.15,
                        help="When converting a directory, fraction to put in val (default 0.15)")
    args = parser.parse_args()

    out_train = Path("data/sessions/val") if args.val else args.output
    out_val   = Path("data/sessions/val")

    src = args.input
    if src.is_dir():
        files = sorted(src.glob("*.jsonl")) + sorted(src.glob("*.csv"))
        if not files:
            print(f"[convert] No .jsonl or .csv files found in {src}")
            sys.exit(1)
        print(f"[convert] Converting {len(files)} file(s) from {src}...")
        converted = []
        for f in files:
            result = convert_file(f, out_train, subject_id=args.subject, fps=args.fps)
            if result:
                converted.append(result)

        # Shuffle a val split
        if len(converted) > 1 and args.val_split > 0 and not args.val:
            import random
            random.shuffle(converted)
            n_val = max(1, int(len(converted) * args.val_split))
            out_val.mkdir(parents=True, exist_ok=True)
            for p in converted[:n_val]:
                p.rename(out_val / p.name)
            print(f"[convert] Moved {n_val} session(s) to val set.")
        print(f"[convert] {len(converted)} sessions converted.")
    elif src.is_file():
        out_dir = Path("data/sessions/val") if args.val else args.output
        result  = convert_file(src, out_dir, subject_id=args.subject, fps=args.fps)
        if result:
            print(f"[convert] Done.")
    else:
        print(f"[convert] Not found: {src}")
        sys.exit(1)

    print("\nNext: python training/train.py")


if __name__ == "__main__":
    main()
