"""
BrowSync — Textual TUI.

Live inference panel running in the server terminal — no separate window needed.
The Textual app is the main process; the WebSocket server runs as an asyncio worker.

Future expansion (from project TODO):
  - Data tab:    view / organise session files
  - Prepare tab: slice, label, and vectorise sessions for training
  - Train tab:   kick off training runs, view loss curves
  - Eval tab:    evaluate model on val set, compare to rule baseline
  - Deploy tab:  hot-swap the ONNX model without restarting the server

Controls
--------
  q         Quit
  r         Recalibrate head tracker (hold neutral pose)
  m         Recalibrate mic baseline
  g         Reset GRU hidden state buffer
  shift+r   Recalibrate all subsystems
  d         Donate session data to Hugging Face Hub
  Ctrl+L    Toggle Textual developer log panel
"""
from __future__ import annotations

import re
import time
from typing import Callable, Optional

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Static
from textual.worker import Worker

from inference.preview import PreviewStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BAR_WIDTH = 12

_MODE_STYLE: dict[str, str] = {
    "ml":         "bold green",
    "rules_only": "bold yellow",
    "mic_head":   "bold cyan",
    "head_only":  "bold blue",
    "noise_only": "bold red",
}

_PHASE_STYLE: dict[str, str] = {
    "settling":  "bold yellow",
    "locked":    "bold green",
    "degraded":  "bold red",
}

# AU pairs: (display label, left key, right key)
_AU_PAIRS = [
    ("InnerUp", "BrowInnerUpLeft",  "BrowInnerUpRight"),
    ("OuterUp", "BrowOuterUpLeft",  "BrowOuterUpRight"),
    ("Lowerer", "BrowLowererLeft",  "BrowLowererRight"),
    ("Pinch",   "BrowPinchLeft",    "BrowPinchRight"),
]


def _bar(value: float) -> str:
    filled = round(max(0.0, min(1.0, value)) * _BAR_WIDTH)
    return "█" * filled + "░" * (_BAR_WIDTH - filled)


def _src(active: bool, label: str) -> str:
    dot = "[green]●[/]" if active else "[red]○[/]"
    return f"{dot} {label}"


_MARKUP_RE = re.compile(r"\[/?[^\[\]]*\]")


def _visible_len(markup: str) -> int:
    """Rendered width of a Rich markup string, ignoring the tags themselves."""
    return len(_MARKUP_RE.sub("", markup))


def _pad_between(left: str, right: str, width: int) -> str:
    """Left-align `left`, right-align `right` within `width` visible columns."""
    gap = width - _visible_len(left) - _visible_len(right)
    if gap < 1:
        gap = 1
    return left + " " * gap + right


def _fmt_duration(seconds: float) -> str:
    total = int(max(0.0, seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _record_indicator(recording: bool, blink_on: bool, elapsed: float, frames: int) -> str:
    """
    Top-right recording indicator.

    Idle      ->  ○ Record          (dim, static)
    Recording ->  ● Recording 01:23 · 7,412 frames   (dot blinks)

    The dot alternates between a filled and hollow glyph rather than being
    blanked, so the label never shifts horizontally while blinking.
    """
    if not recording:
        return "[dim red]○ Record[/]"
    dot = "●" if blink_on else "○"
    return (
        f"[bold red]{dot} Recording[/] "
        f"[red]{_fmt_duration(elapsed)}[/] "
        f"[dim]· {frames:,} frames[/]"
    )


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

class InferencePanel(Static):
    """Live brow AU display: mode, sources, per-AU bar meters."""

    DEFAULT_CSS = """
    InferencePanel {
        height: 1fr;
        padding: 1 2;
    }
    """

    # Blink cadence for the recording dot. Driven by the panel's own timer, not
    # by the 30Hz status bridge, so it stays steady regardless of engine frame
    # rate or whether the server is producing frames at all.
    _BLINK_PERIOD_S = 0.66

    def __init__(self) -> None:
        super().__init__("")
        self._status: Optional[PreviewStatus] = None
        self._blink_on = True

    def on_mount(self) -> None:
        self.set_interval(self._BLINK_PERIOD_S, self._toggle_blink)

    def _content_width(self) -> int:
        """
        Usable columns inside the panel's border and padding.

        Falls back to a sane default before the first layout pass, when
        self.size is still (0, 0).
        """
        width = self.size.width
        if width <= 0:
            return 78
        return max(40, width - 4)   # DEFAULT_CSS padding: 1 2

    def _toggle_blink(self) -> None:
        self._blink_on = not self._blink_on
        # Only repaint while recording — otherwise this would fight the status
        # updates for no visible benefit.
        if self._status is not None and self._status.recording:
            self.update(self._render_text())

    def set_status(self, status: PreviewStatus) -> None:
        self._status = status
        self.update(self._render_text())

    def _render_text(self) -> str:
        s = self._status
        if s is None:
            return "\n  [dim]Waiting for inference engine…[/]"

        # ── header ──────────────────────────────────────────────────────
        mode_style  = _MODE_STYLE.get(s.mode, "bold white")
        phase_style = _PHASE_STYLE.get(s.calib_phase, "bold white")
        model_txt   = "[green]loaded[/]" if s.model_loaded else "[dim]no model[/]"
        header_left = (
            f"  Mode: [{mode_style}]{s.mode}[/]"
            f"   Calibration: [{phase_style}]{s.calib_phase}[/]"
            f"   FPS: [cyan]{s.frames_per_sec:.1f}[/]"
            f"   Model: {model_txt}"
        )
        record = _record_indicator(
            s.recording, self._blink_on, s.recording_elapsed_s, s.recording_frames
        )
        header = "\n" + _pad_between(header_left, record, self._content_width())

        # ── sources ─────────────────────────────────────────────────────
        calib = "  [yellow](calibrating…)[/]" if s.calibrating else ""
        sources = (
            f"\n  {_src(s.eye_face_active, 'Eye/Face')}"
            f"   {_src(s.mic_active, 'Mic')}"
            f"   {_src(s.head_active or s.calibrating, 'Head')}{calib}"
        )

        # ── subsystem calibration status ─────────────────────────────────
        if s.calibrating:
            head_st = f"[yellow]settling {s.head_ready_in_ms / 1000:.1f}s…[/]"
        elif s.head_active:
            head_st = "[green]locked[/]"
        elif s.head_status == "waiting for HMD pose":
            # SteamVR is running but the headset is asleep / off / not worn.
            # This used to render as an endless "calibrating…" because the
            # tracker reported itself available the moment OpenVR connected.
            head_st = "[yellow]waiting for HMD pose (headset asleep?)[/]"
        else:
            head_st = "[dim]unavailable (SteamVR not running?)[/]"

        if s.mic_settling:
            mic_st = f"[yellow]settling {s.mic_ready_in_ms / 1000:.0f}s…[/]"
        elif s.mic_active:
            mic_st = "[green]locked[/]"
        else:
            mic_st = "[dim]unavailable[/]"

        gru_st = "[green]ready[/]" if s.model_loaded else "[dim]no model[/]"
        subsys = f"\n  HEAD {head_st}   MIC {mic_st}   GRU {gru_st}"

        # ── AU bars ─────────────────────────────────────────────────────
        divider = "\n  [dim]" + "─" * 58 + "[/]"
        au_lines = [divider]
        for label, lkey, rkey in _AU_PAIRS:
            lv = s.outputs.get(lkey, 0.0)
            rv = s.outputs.get(rkey, 0.0)
            au_lines.append(
                f"  {label:<8} L  {_bar(lv)}  [cyan]{lv:.2f}[/]"
                f"    {label:<8} R  {_bar(rv)}  [cyan]{rv:.2f}[/]"
            )

        return "\n".join([header, divider, sources, subsys, *au_lines, ""])


class ConsentScreen(ModalScreen):
    """
    Data-sharing consent prompt.

    Renders the disclosure from inference/consent.py verbatim so what the user
    reads and what CONSENT_VERSION records can never drift apart. There is no
    default-selected button: the user has to make an actual choice, and
    dismissing without choosing is treated as "no".
    """

    DEFAULT_CSS = """
    ConsentScreen {
        align: center middle;
    }
    ConsentScreen > Vertical {
        width: 84;
        height: auto;
        max-height: 90%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ConsentScreen Horizontal {
        height: auto;
        align: center middle;
        padding-top: 1;
    }
    ConsentScreen Button {
        margin: 0 2;
    }
    """

    BINDINGS = [Binding("escape", "decline", "Decline")]

    def __init__(self, stale: bool = False) -> None:
        super().__init__()
        self._stale = stale

    def compose(self) -> ComposeResult:
        from inference.consent import (
            CONSENT_VERSION, DISCLOSURE_COLLECTED,
            DISCLOSURE_NOT_COLLECTED, DISCLOSURE_DESTINATION,
        )

        lines = []
        if self._stale:
            lines.append(
                "[bold yellow]What BrowSync collects has changed since you last "
                "agreed. Please review it again.[/]\n"
            )
        lines.append("[bold]Share your recordings to help train BrowSync?[/]\n")
        lines.append("[bold green]What IS collected[/]")
        lines += [f"  {ln}" for ln in DISCLOSURE_COLLECTED]
        lines.append("")
        lines.append("[bold red]What is NOT collected[/]")
        lines += [f"  {ln}" for ln in DISCLOSURE_NOT_COLLECTED]
        lines.append("")
        lines.append("[bold]Where it goes[/]")
        lines.append(f"  {DISCLOSURE_DESTINATION}")
        lines.append("")
        lines.append(
            "[dim]Sharing is entirely optional — BrowSync works exactly the same "
            "either way. You can change your mind at any time with Shift+D.[/]"
        )
        lines.append(f"[dim]Consent version {CONSENT_VERSION}[/]")

        with Vertical():
            yield Static("\n".join(lines))
            with Horizontal():
                yield Button("Share my recordings", variant="success", id="accept")
                yield Button("No thanks", variant="error", id="decline")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "accept")

    def action_decline(self) -> None:
        self.dismiss(False)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

class BrowSyncApp(App):
    """
    BrowSync Textual application.

    Runs the WebSocket inference server as an asyncio worker and displays
    live brow AU values in the terminal.
    """

    CSS = """
    Screen { background: $surface; }
    InferencePanel { border: round $accent; }
    """

    BINDINGS = [
        Binding("q",       "quit",              "Quit"),
        Binding("r",       "recalibrate_head",  "Recal Head"),
        Binding("m",       "recalibrate_mic",   "Recal Mic"),
        Binding("g",       "recalibrate_gru",   "Reset GRU"),
        Binding("shift+r", "recalibrate_all",   "Recal All"),
        # Ctrl+R rather than plain "r", which is already Recalibrate Head.
        Binding("ctrl+r",  "toggle_recording",  "Record"),
        Binding("d",       "donate",            "Donate Data"),
        Binding("D",       "sharing_settings",  "Sharing"),
    ]

    TITLE = "BrowSync"
    SUB_TITLE = "Eyebrow inference — ws://localhost:7720"

    def __init__(
        self,
        server_run_coro,
        on_recalibrate: Callable[[str], None],
        on_donate: Optional[Callable[[], None]] = None,
        on_start_recording: Optional[Callable[[], dict]] = None,
        on_stop_recording: Optional[Callable[[], dict]] = None,
    ) -> None:
        super().__init__()
        self._server_coro    = server_run_coro
        self._on_recalibrate = on_recalibrate
        self._on_donate      = on_donate
        self._on_start_rec   = on_start_recording
        self._on_stop_rec    = on_stop_recording
        self._recording      = False
        self._panel: Optional[InferencePanel] = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield InferencePanel()
        yield Footer()

    async def on_mount(self) -> None:
        self._panel = self.query_one(InferencePanel)
        self.run_worker(
            self._server_coro,
            thread=False,
            exclusive=False,
            exit_on_error=False,
        )

    def on_worker_failed(self, event) -> None:
        self.notify(
            str(event.error),
            title="Server error — check browsync.log",
            severity="error",
            timeout=30,
        )

    def update_status(self, status: PreviewStatus) -> None:
        if self._panel is not None:
            self._panel.set_status(status)

    def action_recalibrate_head(self) -> None:
        self._on_recalibrate("head")
        self.notify("Head tracker recalibrating — hold neutral pose.", title="Recalibrate Head")

    def action_recalibrate_mic(self) -> None:
        self._on_recalibrate("mic")
        self.notify("Mic baseline resetting — settling for ~10s.", title="Recalibrate Mic")

    def action_recalibrate_gru(self) -> None:
        self._on_recalibrate("gru")
        self.notify("GRU buffer cleared.", title="Reset GRU")

    def action_recalibrate_all(self) -> None:
        self._on_recalibrate("all")
        self.notify("All subsystems recalibrating.", title="Recalibrate All")

    def action_toggle_recording(self) -> None:
        if self._on_start_rec is None or self._on_stop_rec is None:
            self.notify("Recording is unavailable.", severity="warning", title="Record")
            return

        if not self._recording:
            ack = self._on_start_rec() or {}
            if ack.get("status") == "recording":
                self._recording = True
                self.notify(
                    "Recording started. Press Ctrl+R again to stop.",
                    title="● Recording",
                )
            else:
                self.notify(
                    f"Could not start recording: {ack.get('status', 'unknown')}",
                    severity="error", title="Record",
                )
            return

        ack = self._on_stop_rec() or {}
        self._recording = False
        frames = ack.get("frame_count", 0)
        secs   = ack.get("duration_s", 0.0)

        if not ack.get("is_useful", False):
            # Too short to be worth training on, so do not offer to share it.
            self.notify(
                f"Stopped — {frames:,} frames ({secs:.0f}s). Too short to be "
                "useful; aim for at least 30 seconds.",
                severity="warning", title="Recording stopped",
            )
            return

        self.notify(
            f"Saved {frames:,} frames ({secs:.0f}s). Press D to share it.",
            title="Recording stopped",
        )

    def action_donate(self) -> None:
        """Share recorded sessions, asking for consent first if needed."""
        from inference.consent import ConsentState

        consent = ConsentState.load()
        if consent.needs_prompt:
            # Never upload off the back of a prompt the user has not answered.
            self.push_screen(ConsentScreen(stale=consent.is_stale), self._after_consent)
            return
        if not consent.allows_upload:
            self.notify(
                "Data sharing is off. Press D again and choose Share to turn it on.",
                severity="warning", title="Donate",
            )
            # Offer the choice again rather than leaving them stuck.
            self.push_screen(ConsentScreen(stale=False), self._after_consent)
            return

        self._start_upload()

    def _after_consent(self, granted: Optional[bool]) -> None:
        from inference.consent import ConsentState

        if granted is None:
            return
        ConsentState.save(granted=bool(granted))
        if granted:
            self.notify("Thank you — sharing enabled.", title="Consent")
            self._start_upload()
        else:
            self.notify(
                "Sharing declined. Recordings stay on your machine.",
                title="Consent",
            )

    def action_sharing_settings(self) -> None:
        """Review or change the data-sharing decision at any time."""
        from inference.consent import ConsentState

        current = ConsentState.load()

        def _handle(granted: Optional[bool]) -> None:
            if granted is None:
                return
            ConsentState.save(granted=bool(granted))
            self.notify(
                "Sharing enabled." if granted
                else "Sharing disabled. Nothing further will be uploaded.",
                title="Sharing",
            )

        self.push_screen(ConsentScreen(stale=current.is_stale), _handle)

    def _start_upload(self) -> None:
        if self._on_donate is None:
            self.notify(
                "Donation not configured — set donation.ingest_url in config.json.",
                severity="warning", title="Donate",
            )
            return

        self.notify("Uploading recorded sessions…", title="Donate")

        def _run():
            try:
                msg = self._on_donate()
            except Exception as e:                      # never kill the UI thread
                msg = f"Upload failed: {type(e).__name__}: {e}"
            self.call_from_thread(
                self.notify, msg or "Upload complete.", title="Donation",
            )

        import threading
        threading.Thread(target=_run, daemon=True).start()


# ---------------------------------------------------------------------------
# Bridge (drop-in replacement for PreviewWindow, used by server.py)
# ---------------------------------------------------------------------------

class _TUIBridge:
    """
    Passes PreviewStatus updates from the inference thread to the Textual app.
    Has the same start/stop/update interface as PreviewWindow so server.py
    doesn't need to know whether a GUI or TUI is in use.

    Updates are throttled to ~30 fps to avoid saturating Textual's event loop.
    """

    _PREVIEW_HZ = 30.0
    _PREVIEW_DT = 1.0 / _PREVIEW_HZ

    def __init__(self) -> None:
        self._app: Optional[BrowSyncApp] = None
        self._last_update: float = 0.0

    def set_app(self, app: BrowSyncApp) -> None:
        self._app = app

    def start(self) -> None:
        pass  # app started externally in main()

    def stop(self) -> None:
        pass  # app stopped externally in main()

    def update(self, status: PreviewStatus) -> None:
        now = time.monotonic()
        if now - self._last_update < self._PREVIEW_DT:
            return
        self._last_update = now
        if self._app is not None:
            try:
                self._app.call_from_thread(self._app.update_status, status)
            except Exception:
                pass

# ---------------------------------------------------------------------------
# EASTER EGG! Bjork
# ---------------------------------------------------------------------------
# We love python... what a odd language... syntax error... you forgot a ;
# 
# SyntaxError: unexpected token 'browsync' 