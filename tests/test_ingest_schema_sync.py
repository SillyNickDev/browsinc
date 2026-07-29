"""
Guards the constants the ingest Space duplicates from data/schema.py.

The Space is deployed independently and cannot import the desktop codebase, so
it hardcodes NUM_INPUTS, NUM_BROW_OUTPUTS and the set of bipolar feature
indices. If the schema changes and those constants are not updated, the
endpoint silently starts rejecting valid donations — or worse, accepting
out-of-range values — for exactly the features that moved.

Run: python tests/test_ingest_schema_sync.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "ingest_space"))

from data.schema import (
    NUM_INPUTS, NUM_BROW_OUTPUTS, SIGNED_FEATURES, INPUT_INDEX,
    ALL_INPUT_FEATURES,
)
from inference.consent import CONSENT_VERSION


WANTED = {
    "NUM_INPUTS", "NUM_BROW_OUTPUTS",
    "SIGNED_INDICES", "ACCEPTED_CONSENT_VERSIONS",
}


def _load_ingest_constants() -> dict:
    """
    Read the Space's module-level constants without importing it — importing
    pulls in fastapi/huggingface_hub, which need not be installed to run this
    check.

    Parsed via AST and evaluated with ast.literal_eval so nothing in the Space
    is executed.
    """
    import ast

    src = (Path(__file__).parent.parent / "ingest_space" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    out: dict = {}

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or target.id not in WANTED:
                continue
            value = node.value
            # frozenset({...}) / set({...}) wrappers
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                    and value.func.id in ("frozenset", "set") and value.args:
                value = value.args[0]
            try:
                out[target.id] = ast.literal_eval(value)
            except ValueError:
                pass
    return out


def main() -> int:
    ns = _load_ingest_constants()
    failures = []

    if ns.get("NUM_INPUTS") != NUM_INPUTS:
        failures.append(f"NUM_INPUTS: space={ns.get('NUM_INPUTS')} schema={NUM_INPUTS}")

    if ns.get("NUM_BROW_OUTPUTS") != NUM_BROW_OUTPUTS:
        failures.append(
            f"NUM_BROW_OUTPUTS: space={ns.get('NUM_BROW_OUTPUTS')} schema={NUM_BROW_OUTPUTS}"
        )

    expected = frozenset(INPUT_INDEX[n] for n in SIGNED_FEATURES)
    actual = ns.get("SIGNED_INDICES", frozenset())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing:
            failures.append(
                "SIGNED_INDICES missing (valid negatives would be REJECTED): "
                + ", ".join(f"{i}={ALL_INPUT_FEATURES[i]}" for i in missing)
            )
        if extra:
            failures.append(
                "SIGNED_INDICES extra (invalid negatives would be ACCEPTED): "
                + ", ".join(f"{i}={ALL_INPUT_FEATURES[i]}" for i in extra)
            )

    accepted = ns.get("ACCEPTED_CONSENT_VERSIONS", set())
    if CONSENT_VERSION not in accepted:
        failures.append(
            f"ACCEPTED_CONSENT_VERSIONS={sorted(accepted)} does not include the "
            f"client's CONSENT_VERSION={CONSENT_VERSION!r} — every upload would be rejected"
        )

    if failures:
        print("FAIL — ingest_space/app.py is out of sync with data/schema.py:")
        for f in failures:
            print("  -", f)
        return 1

    print(f"OK — ingest constants match schema "
          f"({NUM_INPUTS} inputs, {NUM_BROW_OUTPUTS} outputs, "
          f"{len(expected)} signed, consent v{CONSENT_VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
