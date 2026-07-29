"""
BrowSync — Data donation consent.

Single source of truth for whether this user has agreed to share recorded
sessions. Nothing in the codebase may upload anything without calling
`ConsentState.load(...).allows_upload` first.

Design rules, in priority order:

  1. Default is opt-OUT. An absent, unreadable or malformed config means "no".
  2. Consent is versioned. If what we collect changes, CONSENT_VERSION is
     bumped and previously granted consent stops counting until the user is
     asked again — consent to an older disclosure is not consent to a new one.
  3. Consent is revocable at any time, and revoking takes effect immediately.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("browsync.consent")

# Bump this whenever the DISCLOSURE below changes in substance — i.e. whenever
# the set of things collected or where they are sent changes. Adding a field to
# the payload is a substantive change.
CONSENT_VERSION = "1"

DEFAULT_CONFIG_PATH = Path("config.json")


# What the user is agreeing to. Kept here, next to the version, so the two can
# never drift apart. The TUI renders this verbatim.
DISCLOSURE_COLLECTED = [
    "52 numeric tracking features per frame, about 90 times a second:",
    "    eye openness / gaze, lower-face shapes, head pose and motion,",
    "    and voice prosody (pitch and loudness as plain numbers).",
    "8 eyebrow values, either estimated or from Quest Pro hardware.",
    "A random session ID, and which sources were active.",
]

DISCLOSURE_NOT_COLLECTED = [
    "No audio. Your microphone is analysed into numbers locally and the",
    "    audio itself is never stored or transmitted.",
    "No video or images of any kind.",
    "No name, username, email, or VRChat identity.",
    "No location, and no persistent identifier linking sessions to you.",
]

DISCLOSURE_DESTINATION = (
    "Recordings you choose to share are uploaded to a public Hugging Face "
    "dataset used to train the BrowSync model. Once published they cannot be "
    "un-published. Nothing is uploaded unless you turn recording on and agree "
    "to share that session."
)


@dataclass
class ConsentState:
    granted: bool = False
    version: str = ""
    granted_at: str = ""

    @property
    def allows_upload(self) -> bool:
        """
        The single gate every upload path must consult.

        Requires BOTH an explicit grant AND that the grant was made against the
        current disclosure — stale consent is treated as no consent.
        """
        return bool(self.granted) and self.version == CONSENT_VERSION

    @property
    def needs_prompt(self) -> bool:
        """True if the user has never answered, or answered an older version."""
        if not self.version:
            return True
        return self.version != CONSENT_VERSION

    @property
    def is_stale(self) -> bool:
        """Previously granted, but against an out-of-date disclosure."""
        return bool(self.granted) and self.version != CONSENT_VERSION

    # -- Persistence ---------------------------------------------------------

    @staticmethod
    def load(config_path: Path = DEFAULT_CONFIG_PATH) -> "ConsentState":
        """Read consent from config.json. Any failure yields opt-out."""
        try:
            with open(config_path, encoding="utf-8-sig") as f:
                cfg = json.load(f)
            c = cfg.get("donation", {}).get("consent", {})
            if not isinstance(c, dict):
                return ConsentState()
            return ConsentState(
                granted=bool(c.get("granted", False)),
                version=str(c.get("version", "")),
                granted_at=str(c.get("granted_at", "")),
            )
        except FileNotFoundError:
            return ConsentState()
        except (json.JSONDecodeError, OSError, AttributeError) as e:
            # Never fail open: an unreadable config means we do not have consent.
            log.warning(f"[Consent] Could not read consent ({e}); treating as not granted.")
            return ConsentState()

    @staticmethod
    def save(granted: bool, config_path: Path = DEFAULT_CONFIG_PATH) -> "ConsentState":
        """
        Record the user's decision, preserving the rest of config.json.

        Writes via a temporary file and replaces atomically so an interrupted
        write cannot leave the user with a corrupt config (and therefore, per
        load(), a silent opt-out they never chose).
        """
        state = ConsentState(
            granted=granted,
            version=CONSENT_VERSION,
            granted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

        cfg = {}
        try:
            with open(config_path, encoding="utf-8-sig") as f:
                cfg = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            cfg = {}

        cfg.setdefault("donation", {})["consent"] = {
            "granted":    state.granted,
            "version":    state.version,
            "granted_at": state.granted_at,
        }

        tmp = config_path.with_suffix(config_path.suffix + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            tmp.replace(config_path)
            log.info(f"[Consent] Recorded: granted={granted} version={CONSENT_VERSION}")
        except OSError as e:
            log.error(f"[Consent] Failed to save consent: {e}")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return state

    @staticmethod
    def revoke(config_path: Path = DEFAULT_CONFIG_PATH) -> "ConsentState":
        return ConsentState.save(granted=False, config_path=config_path)


def load_ingest_url(config_path: Path = DEFAULT_CONFIG_PATH) -> Optional[str]:
    """Read the donation ingest endpoint from config.json, if configured."""
    try:
        with open(config_path, encoding="utf-8-sig") as f:
            cfg = json.load(f)
        url = cfg.get("donation", {}).get("ingest_url", "")
        return url or None
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
