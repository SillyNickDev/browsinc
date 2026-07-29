"""
BrowSync — Synthetic session generator (independent-ground-truth edition).

Generates procedurally plausible training sessions covering all 52 input
features AND an independent brow ground truth.

WHY THE GROUND TRUTH IS INDEPENDENT
-----------------------------------
Previous versions labelled every frame with `RuleBasedEstimator`. Training then
optimised `(rule + scale*residual - target)**2` where `target == rule`, so the
optimal residual was exactly zero everywhere: the GRU was being trained to
output nothing, and the only thing left in the objective was the estimator's own
procedural noise. Synthetic data could not teach the model anything.

Now each expression state carries an explicit brow pose (`brow`), derived from
FACS co-occurrence rather than from the rule estimator. Several states encode
patterns the rule base structurally *cannot* produce — sadness (AU1+AU4: inner
brow raise WITH a furrow) is the clearest, because the rules make pinch oppose
inner raise. That difference is exactly the residual the GRU has to learn.

MATCHING LIVE FEATURE DISTRIBUTIONS
-----------------------------------
Synthetic inputs are generated to match what the live pipeline actually
produces, because a mismatch here is silently fatal — the model overfits to a
signal that looks different in production:

  * Prosody updates at 10 Hz and is HELD between updates (staircase), matching
    inference/microphone.py ANALYSIS_WINDOW = 0.10s. It is not smooth at 90 Hz.
  * PitchDelta / EnergyDelta use the live definition: (newest - oldest) over a
    10-sample history at 10 Hz (~0.9 s span), scaled by 3.0. The old generator
    used an 11 ms single-frame difference scaled by 9.0 — a different quantity
    by two orders of magnitude.
  * IsSpeaking is binary, thresholded on energy, as the live VAD produces. It is
    not a smooth 0..1 ramp.
  * PitchDelta2 / EnergyDelta2 use the same definition as
    ws_server.server.inject_frame_deltas — the frame-to-frame change in the
    corresponding first derivative.

Usage:
    python data/synthetic/generate_synthetic.py --sessions 60 --frames 2700
    # 60 sessions x 2700 frames = 60 x 30 seconds at 90fps
"""

import argparse
import json
import math
import random
import sys as _sys
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data.schema import (
    BrowFrame, INPUT_INDEX, OUTPUT_INDEX, NUM_INPUTS, NUM_BROW_OUTPUTS,
    BROW_OUTPUTS, SIGNED_FEATURES, FEATURE_LO, FEATURE_HI,
    LABEL_SOURCE_SYNTHETIC,
)


# Must match inference/microphone.py ANALYSIS_WINDOW (0.10 s).
PROSODY_HZ = 10.0
# Must match MicrophoneProcessor._pitch_history / _energy_history maxlen.
PROSODY_HISTORY = 10
# Must match the *3.0 scaling applied in MicrophoneProcessor._analyse.
PROSODY_DELTA_SCALE = 3.0
# Live VAD threshold (energy_abs > 0.15 -> IsSpeaking = 1.0).
VAD_ENERGY_THRESHOLD = 0.15


# ---------------------------------------------------------------------------
# Per-session subject profile
# ---------------------------------------------------------------------------

@dataclass
class SubjectProfile:
    """
    Per-session variation. Without this every session is the same person with
    the same tracker, and the model learns one rigid input->brow mapping that
    does not transfer to a different user or headset fit.
    """
    expressivity:      float   # global gain on brow ground truth
    brow_neutral:      float   # resting brow position (some people sit higher)
    asym_gain:         float   # multiplicative L/R difference
    asym_offset:       float   # additive L/R difference
    flash_gain:        float   # how strongly they brow-flash on speech emphasis
    eye_open_baseline: float   # neutral lid aperture for this fit
    tracker_noise:     float   # per-frame sensor noise stddev
    dropout_rate:      float   # probability per frame of starting a tracker stall
    prosody_lag_frames: int    # audio pipeline latency relative to face tracking
    blink_rate_hz:     float   # spontaneous blink frequency
    head_gain:         float   # how much this person moves their head

    @staticmethod
    def sample(rng: random.Random) -> "SubjectProfile":
        return SubjectProfile(
            expressivity      = rng.uniform(0.60, 1.40),
            brow_neutral      = rng.uniform(0.00, 0.15),
            asym_gain         = rng.gauss(0.0, 0.08),
            asym_offset       = rng.gauss(0.0, 0.03),
            flash_gain        = rng.uniform(0.5, 1.6),
            eye_open_baseline = rng.uniform(0.55, 0.80),
            tracker_noise     = rng.uniform(0.004, 0.028),
            dropout_rate      = rng.uniform(0.0, 0.0015),
            prosody_lag_frames= rng.randint(0, 9),      # 0-100ms audio latency
            blink_rate_hz     = rng.uniform(0.15, 0.45),
            head_gain         = rng.uniform(0.5, 1.5),
        )


# ---------------------------------------------------------------------------
# Expression state catalogue
# ---------------------------------------------------------------------------
# `face`: input-side feature targets (eye/face/head/prosody intent).
# `brow`: OUTPUT ground truth — the actual brow pose for this expression.
#
# Brow poses follow FACS co-occurrence, NOT the rule estimator. Where they
# disagree with the rules is precisely where the model has something to learn.
# ---------------------------------------------------------------------------

EXPRESSION_STATES = {
    "neutral": {
        "face": {"EyeOpenessLeft": 0.65, "EyeOpenessRight": 0.65},
        "brow": {},
    },
    "smile_soft": {
        "face": {
            "EyeOpenessLeft": 0.70, "EyeOpenessRight": 0.70,
            "LipCornerPullLeft": 0.55, "LipCornerPullRight": 0.55,
            "CheekRaiserLeft": 0.35, "CheekRaiserRight": 0.35,
        },
        # Duchenne cheek raise mechanically pulls the brow down a touch.
        "brow": {"BrowOuterUpLeft": 0.10, "BrowOuterUpRight": 0.10,
                 "BrowLowererLeft": 0.12, "BrowLowererRight": 0.12},
    },
    "smile_big": {
        "face": {
            "EyeOpenessLeft": 0.75, "EyeOpenessRight": 0.75,
            "LipCornerPullLeft": 0.85, "LipCornerPullRight": 0.85,
            "CheekRaiserLeft": 0.70, "CheekRaiserRight": 0.70,
            "MouthOpen": 0.30,
        },
        "brow": {"BrowLowererLeft": 0.22, "BrowLowererRight": 0.22},
    },
    "surprise": {
        "face": {
            "EyeOpenessLeft": 0.95, "EyeOpenessRight": 0.95,
            "EyeWideLeft": 0.80, "EyeWideRight": 0.80,
            "JawOpen": 0.60, "MouthOpen": 0.55,
            "HeadPitch": 0.15, "HeadY": 0.06,
            "EnergyNorm": 0.60,
        },
        # AU1 + AU2, full raise, no furrow.
        "brow": {"BrowInnerUpLeft": 0.88, "BrowInnerUpRight": 0.88,
                 "BrowOuterUpLeft": 0.82, "BrowOuterUpRight": 0.82},
    },
    "question": {
        "face": {
            "EyeOpenessLeft": 0.72, "EyeOpenessRight": 0.72,
            "HeadRoll": 0.28, "HeadPitch": 0.08,
            "IsSpeaking": 1.0, "EnergyNorm": 0.55, "PitchNorm": 0.72,
        },
        "brow": {"BrowInnerUpLeft": 0.52, "BrowInnerUpRight": 0.52,
                 "BrowOuterUpLeft": 0.48, "BrowOuterUpRight": 0.48},
    },
    "concentration": {
        "face": {
            "EyeOpenessLeft": 0.55, "EyeOpenessRight": 0.55,
            "EyeSquintLeft": 0.30, "EyeSquintRight": 0.30,
            "LipCornerDepressorLeft": 0.20, "LipCornerDepressorRight": 0.20,
            "HeadPitch": -0.20,
        },
        "brow": {"BrowLowererLeft": 0.58, "BrowLowererRight": 0.58,
                 "BrowPinchLeft": 0.46, "BrowPinchRight": 0.46},
    },
    "frown": {
        "face": {
            "EyeOpenessLeft": 0.60, "EyeOpenessRight": 0.60,
            "EyeSquintLeft": 0.25, "EyeSquintRight": 0.25,
            "LipCornerDepressorLeft": 0.55, "LipCornerDepressorRight": 0.55,
            "LipStretchLeft": 0.20, "LipStretchRight": 0.20,
            "EmotionValence": -0.60, "EmotionArousal": 0.40, "EmotionConfidence": 0.70,
        },
        # Sadness is AU1 + AU4: the inner brow RAISES while the brow furrows.
        # The rule base subtracts inner raise from pinch, so it cannot express
        # this at all. This is the single most valuable residual in the set.
        "brow": {"BrowInnerUpLeft": 0.42, "BrowInnerUpRight": 0.42,
                 "BrowLowererLeft": 0.55, "BrowLowererRight": 0.55,
                 "BrowPinchLeft": 0.62, "BrowPinchRight": 0.62},
    },
    "talking_neutral": {
        "face": {
            "EyeOpenessLeft": 0.68, "EyeOpenessRight": 0.68,
            "JawOpen": 0.25, "MouthOpen": 0.30,
            "IsSpeaking": 1.0, "EnergyNorm": 0.55, "PitchNorm": 0.50,
        },
        "brow": {"BrowInnerUpLeft": 0.16, "BrowInnerUpRight": 0.16,
                 "BrowOuterUpLeft": 0.12, "BrowOuterUpRight": 0.12},
    },
    "talking_animated": {
        "face": {
            "EyeOpenessLeft": 0.75, "EyeOpenessRight": 0.75,
            "LipCornerPullLeft": 0.30, "LipCornerPullRight": 0.30,
            "JawOpen": 0.35, "MouthOpen": 0.40,
            "IsSpeaking": 1.0, "EnergyNorm": 0.75, "PitchNorm": 0.62,
            "EmotionArousal": 0.55, "EmotionConfidence": 0.65,
        },
        "brow": {"BrowInnerUpLeft": 0.38, "BrowInnerUpRight": 0.38,
                 "BrowOuterUpLeft": 0.32, "BrowOuterUpRight": 0.32},
    },
    "listening": {
        "face": {
            "EyeOpenessLeft": 0.67, "EyeOpenessRight": 0.67,
            "HeadRoll": 0.10, "IsSpeaking": 0.0,
        },
        "brow": {"BrowInnerUpLeft": 0.14, "BrowInnerUpRight": 0.14},
    },
    "head_tilt_curiosity": {
        "face": {
            "EyeOpenessLeft": 0.70, "EyeOpenessRight": 0.70,
            "HeadRoll": 0.48, "HeadPitch": 0.05,
        },
        "brow": {"BrowInnerUpLeft": 0.46, "BrowInnerUpRight": 0.46,
                 "BrowOuterUpLeft": 0.38, "BrowOuterUpRight": 0.38},
    },
    "nod_agreement": {
        "face": {"EyeOpenessLeft": 0.67, "EyeOpenessRight": 0.67, "HeadPitch": 0.20},
        "brow": {"BrowInnerUpLeft": 0.26, "BrowInnerUpRight": 0.26,
                 "BrowOuterUpLeft": 0.20, "BrowOuterUpRight": 0.20},
    },
    "whisper": {
        "face": {
            "EyeOpenessLeft": 0.63, "EyeOpenessRight": 0.63,
            "JawOpen": 0.10,
            "IsSpeaking": 1.0, "EnergyNorm": 0.18, "PitchNorm": 0.45,
        },
        # Conspiratorial: slight raise plus slight furrow simultaneously.
        "brow": {"BrowInnerUpLeft": 0.30, "BrowInnerUpRight": 0.30,
                 "BrowLowererLeft": 0.20, "BrowLowererRight": 0.20},
    },
    "excited": {
        "face": {
            "EyeOpenessLeft": 0.80, "EyeOpenessRight": 0.80,
            "EyeWideLeft": 0.30, "EyeWideRight": 0.30,
            "LipCornerPullLeft": 0.45, "LipCornerPullRight": 0.45,
            "JawOpen": 0.28,
            "IsSpeaking": 1.0, "EnergyNorm": 0.85, "PitchNorm": 0.72,
            "EmotionArousal": 0.80, "EmotionValence": 0.60, "EmotionConfidence": 0.80,
            "HeadPitch": 0.08,
        },
        "brow": {"BrowInnerUpLeft": 0.62, "BrowInnerUpRight": 0.62,
                 "BrowOuterUpLeft": 0.58, "BrowOuterUpRight": 0.58},
    },
    "pensive": {
        "face": {
            "EyeOpenessLeft": 0.55, "EyeOpenessRight": 0.55,
            "GazeVerticalLeft": -0.20, "GazeVerticalRight": -0.20,
            "IsSpeaking": 0.0, "EnergyNorm": 0.05,
            "HeadPitch": -0.12, "HeadZ": -0.08,
        },
        # Another AU1+AU4 blend the rule base cannot represent.
        "brow": {"BrowInnerUpLeft": 0.24, "BrowInnerUpRight": 0.24,
                 "BrowLowererLeft": 0.34, "BrowLowererRight": 0.34,
                 "BrowPinchLeft": 0.30, "BrowPinchRight": 0.30},
    },
    "recoil_surprise": {
        "face": {
            "EyeOpenessLeft": 0.90, "EyeOpenessRight": 0.90,
            "EyeWideLeft": 0.60, "EyeWideRight": 0.60,
            "HeadZ": 0.25, "HeadY": -0.08,
            "EnergyNorm": 0.40,
        },
        "brow": {"BrowInnerUpLeft": 0.92, "BrowInnerUpRight": 0.92,
                 "BrowOuterUpLeft": 0.86, "BrowOuterUpRight": 0.86},
    },
    "skeptical": {
        # Unilateral brow raise — the model can only learn L/R independence
        # from asymmetric states like this one.
        "face": {
            "EyeOpenessLeft": 0.66, "EyeOpenessRight": 0.60,
            "EyeSquintRight": 0.35,
            "LipCornerPullLeft": 0.20,
            "HeadRoll": -0.15,
        },
        "brow": {"BrowInnerUpLeft": 0.20, "BrowOuterUpLeft": 0.62,
                 "BrowLowererRight": 0.40, "BrowPinchRight": 0.28},
    },
}

# Transition weights — how likely each state is to follow in conversation.
# `blink` is deliberately NOT a state: it is an overlay event (see BlinkGenerator).
STATE_TRANSITIONS = {
    "neutral":             {"talking_neutral": 0.24, "smile_soft": 0.12, "listening": 0.18, "head_tilt_curiosity": 0.08, "neutral": 0.12, "concentration": 0.08, "pensive": 0.08, "skeptical": 0.10},
    "talking_neutral":     {"talking_animated": 0.22, "neutral": 0.18, "question": 0.14, "smile_soft": 0.12, "talking_neutral": 0.12, "whisper": 0.08, "excited": 0.08, "skeptical": 0.06},
    "talking_animated":    {"talking_neutral": 0.27, "smile_big": 0.14, "question": 0.13, "surprise": 0.09, "talking_animated": 0.15, "excited": 0.12, "recoil_surprise": 0.05, "skeptical": 0.05},
    "smile_soft":          {"smile_big": 0.18, "talking_animated": 0.20, "neutral": 0.30, "listening": 0.15, "smile_soft": 0.17},
    "smile_big":           {"smile_soft": 0.38, "talking_animated": 0.22, "neutral": 0.25, "smile_big": 0.15},
    "surprise":            {"neutral": 0.26, "talking_animated": 0.26, "smile_soft": 0.18, "question": 0.18, "recoil_surprise": 0.12},
    "question":            {"talking_neutral": 0.26, "listening": 0.22, "neutral": 0.18, "head_tilt_curiosity": 0.16, "question": 0.10, "skeptical": 0.08},
    "concentration":       {"neutral": 0.31, "frown": 0.18, "talking_neutral": 0.22, "concentration": 0.18, "pensive": 0.11},
    "frown":               {"neutral": 0.31, "concentration": 0.23, "talking_neutral": 0.22, "frown": 0.13, "pensive": 0.11},
    "listening":           {"neutral": 0.26, "nod_agreement": 0.20, "head_tilt_curiosity": 0.19, "talking_neutral": 0.19, "listening": 0.10, "skeptical": 0.06},
    "head_tilt_curiosity": {"listening": 0.28, "neutral": 0.26, "question": 0.25, "head_tilt_curiosity": 0.12, "smile_soft": 0.09},
    "nod_agreement":       {"listening": 0.40, "neutral": 0.33, "talking_neutral": 0.27},
    "whisper":             {"talking_neutral": 0.35, "neutral": 0.30, "listening": 0.20, "smile_soft": 0.15},
    "excited":             {"talking_animated": 0.30, "smile_big": 0.20, "talking_neutral": 0.25, "neutral": 0.15, "surprise": 0.10},
    "pensive":             {"neutral": 0.40, "concentration": 0.25, "listening": 0.20, "talking_neutral": 0.15},
    "recoil_surprise":     {"surprise": 0.40, "neutral": 0.35, "talking_animated": 0.25},
    "skeptical":           {"neutral": 0.30, "talking_neutral": 0.25, "question": 0.20, "concentration": 0.15, "skeptical": 0.10},
}

# Total dwell time per state (frames at 90fps), INCLUDING the onset ramp.
STATE_DURATIONS = {
    "neutral":             (60,  270),
    "talking_neutral":     (90,  360),
    "talking_animated":    (60,  240),
    "smile_soft":          (45,  180),
    "smile_big":           (30,  120),
    "surprise":            (15,   60),
    "question":            (45,  150),
    "concentration":       (90,  360),
    "frown":               (45,  200),
    "listening":           (90,  360),
    "head_tilt_curiosity": (45,  150),
    "nod_agreement":       (18,   55),
    "whisper":             (60,  180),
    "excited":             (45,  180),
    "pensive":             (90,  300),
    "recoil_surprise":     (10,   30),
    "skeptical":           (40,  160),
}

# Onset (transition-in) duration per state, in seconds. Fast expressions snap;
# reflective ones ease in. Previously the generator interpolated across the
# ENTIRE state duration, so an expression never actually held — it was always
# mid-morph toward the next state, and the model never saw a sustained pose.
STATE_ONSET_SECS = {
    "surprise":         (0.06, 0.13),
    "recoil_surprise":  (0.05, 0.10),
    "nod_agreement":    (0.10, 0.20),
    "excited":          (0.10, 0.25),
    "smile_big":        (0.12, 0.28),
    "question":         (0.12, 0.30),
    "skeptical":        (0.15, 0.35),
    "concentration":    (0.25, 0.60),
    "pensive":          (0.30, 0.70),
    "frown":            (0.20, 0.50),
}
DEFAULT_ONSET_SECS = (0.15, 0.40)


def sample_next_state(current: str, rng: random.Random) -> str:
    transitions = STATE_TRANSITIONS.get(current, {"neutral": 1.0})
    states  = list(transitions.keys())
    weights = list(transitions.values())
    return rng.choices(states, weights=weights, k=1)[0]


def state_to_vector(state_name: str, noise_scale: float, rng: random.Random) -> np.ndarray:
    """
    Convert a named state to a full input feature vector with optional noise.

    Range clamping comes from data.schema.SIGNED_FEATURES. The previous version
    hardcoded "head features are [-1,1], everything else is [0,1]", which
    silently zeroed EmotionValence (-0.60 in `frown`) and GazeVertical (-0.20 in
    `pensive`) — the exact bug its docstring claimed to have fixed.
    """
    vec = np.zeros(NUM_INPUTS, dtype=np.float32)
    state = EXPRESSION_STATES.get(state_name, {}).get("face", {})
    for feat, val in state.items():
        idx = INPUT_INDEX.get(feat)
        if idx is None:
            continue
        noisy = val + rng.gauss(0, noise_scale)
        lo = -1.0 if feat in SIGNED_FEATURES else 0.0
        vec[idx] = float(np.clip(noisy, lo, 1.0))
    return vec


def state_to_brow(state_name: str) -> np.ndarray:
    """Ground-truth brow pose for a named state. Independent of RuleBasedEstimator."""
    vec = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)
    brow = EXPRESSION_STATES.get(state_name, {}).get("brow", {})
    for au, val in brow.items():
        idx = OUTPUT_INDEX.get(au)
        if idx is not None:
            vec[idx] = val
    return vec


def smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Blink generator — overlay event, not a Markov state
# ---------------------------------------------------------------------------

class BlinkGenerator:
    """
    Spontaneous blinks as fast overlay events.

    Blinks used to be an EXPRESSION_STATE, which meant they were reached through
    the Markov chain and then interpolated over the whole state duration — a
    physiological ~120ms event got smeared across 45+ frames and the eye never
    actually closed. Real blinks are 100-150ms with a fast close and a slower
    reopen, and they must be able to occur during any expression.
    """

    def __init__(self, profile: SubjectProfile, fps: float, rng: random.Random):
        self._rng = rng
        self._fps = fps
        self._rate = profile.blink_rate_hz
        self._t = 0.0
        self._next = self._sample_interval()
        self._active_start = None
        self._duration = 0.0

    def _sample_interval(self) -> float:
        # Blink intervals are roughly exponential with a refractory floor.
        return max(0.8, self._rng.expovariate(self._rate))

    def step(self, dt: float) -> float:
        """Return lid-closure amount in [0, 1]; 0 = fully open."""
        self._t += dt

        if self._active_start is None and self._t >= self._next:
            self._active_start = self._t
            self._duration = self._rng.uniform(0.10, 0.15)

        if self._active_start is None:
            return 0.0

        elapsed = self._t - self._active_start
        if elapsed >= self._duration:
            self._active_start = None
            self._next = self._t + self._sample_interval()
            return 0.0

        phase = elapsed / self._duration
        # Fast close (first 35%), slower reopen.
        if phase < 0.35:
            return smoothstep(phase / 0.35)
        return 1.0 - smoothstep((phase - 0.35) / 0.65)


# ---------------------------------------------------------------------------
# Head motion physics simulator
# ---------------------------------------------------------------------------

class HeadMotionSimulator:
    """
    Second-order spring-damper that tracks state-machine head intent and
    produces all 11 HEAD_MOTION_FEATURES with realistic dynamics.

    Output scaling matches inference/head_motion.py:
      Pitch vel x(45/180)=0.250   Roll x(30/180)=0.167   Yaw x(60/180)=0.333
      HeadY vel x(0.30/0.50)=0.600
      Pitch accel x(45/600)=0.075  HeadY accel x(0.30/2.0)=0.150
    """

    K = 16.0   # spring stiffness  (w0^2 = 16, w0 = 4 rad/s)
    B = 8.0    # critical damping  (2 * sqrt(K) * zeta, zeta = 1)

    def __init__(self, fps: float = 90.0):
        self._dt = 1.0 / fps
        self.reset()

    def reset(self):
        self._pitch = self._roll = self._yaw = 0.0
        self._head_y = self._head_z = 0.0
        self._vp = self._vr = self._vy = 0.0
        self._vty = self._vtz = 0.0

    def step(self, t_pitch, t_roll, t_yaw, t_head_y, t_head_z) -> dict:
        dt = self._dt

        def spring(pos, vel, target):
            force = self.K * (target - pos) - self.B * vel
            vel_n = vel + force * dt
            return pos + vel_n * dt, vel_n

        vp_prev, vty_prev = self._vp, self._vty

        self._pitch,  self._vp  = spring(self._pitch,  self._vp,  t_pitch)
        self._roll,   self._vr  = spring(self._roll,   self._vr,  t_roll)
        self._yaw,    self._vy  = spring(self._yaw,    self._vy,  t_yaw)
        self._head_y, self._vty = spring(self._head_y, self._vty, t_head_y)
        self._head_z, self._vtz = spring(self._head_z, self._vtz, t_head_z)

        pitch_accel  = (self._vp  - vp_prev)  / dt
        head_y_accel = (self._vty - vty_prev) / dt

        c = np.clip
        return {
            "HeadPitch":      float(c(self._pitch,  -1.0, 1.0)),
            "HeadRoll":       float(c(self._roll,   -1.0, 1.0)),
            "HeadYaw":        float(c(self._yaw,    -1.0, 1.0)),
            "HeadY":          float(c(self._head_y, -1.0, 1.0)),
            "HeadZ":          float(c(self._head_z, -1.0, 1.0)),
            "HeadPitchVel":   float(c(self._vp  * 0.250,  -1.0, 1.0)),
            "HeadRollVel":    float(c(self._vr  * 0.167,  -1.0, 1.0)),
            "HeadYawVel":     float(c(self._vy  * 0.333,  -1.0, 1.0)),
            "HeadYVel":       float(c(self._vty * 0.600,  -1.0, 1.0)),
            "HeadPitchAccel": float(c(pitch_accel  * 0.075, -1.0, 1.0)),
            "HeadYAccel":     float(c(head_y_accel * 0.150, -1.0, 1.0)),
        }


# ---------------------------------------------------------------------------
# Prosody / microphone simulator
# ---------------------------------------------------------------------------

class ProsodySimulator:
    """
    Simulates microphone prosody at the SAME rate and with the SAME feature
    definitions as inference/microphone.py, then holds values between updates.

    The live processor analyses a 0.10 s window (10 Hz) and the server samples
    whatever the latest value is at 90 fps, so live prosody features are
    staircases with ~9 identical frames per step. Generating smooth 90 Hz
    prosody made synthetic data trivially distinguishable from production data.
    """

    def __init__(self, fps: float, rng: random.Random):
        self._rng = rng
        self._dt = 1.0 / fps
        self._t = 0.0
        self._acc = 0.0
        self._update_period = 1.0 / PROSODY_HZ

        self._pitch = 0.50
        self._energy = 0.0
        self._speaking = 0.0
        self._next_syl = 0.0
        self._syl_interval = 0.17

        self._pitch_hist:  deque = deque(maxlen=PROSODY_HISTORY)
        self._energy_hist: deque = deque(maxlen=PROSODY_HISTORY)
        self._onsets: deque = deque(maxlen=8)
        self._prev_energy = 0.0

        self._held = {
            "PitchNorm": 0.5, "PitchDelta": 0.0,
            "EnergyNorm": 0.0, "EnergyDelta": 0.0,
            "SpeechRate": 0.0, "IsSpeaking": 0.0,
        }
        # Energy burst envelope lives at 90fps so brow flashes can be timed to it.
        self._burst_env = 0.0

    @property
    def burst_envelope(self) -> float:
        """Fast syllabic emphasis envelope, used to time brow flashes."""
        return self._burst_env

    def step(self, t_pitch: float, t_energy: float, t_speaking: float) -> dict:
        self._t += self._dt
        self._acc += self._dt

        # Syllabic bursts run at frame rate (they drive the brow flash timing),
        # but only the 10 Hz samples of them reach the feature vector.
        self._burst_env *= math.exp(-self._dt / 0.09)
        if t_speaking > 0.5 and self._t >= self._next_syl:
            self._syl_interval = max(0.08, self._rng.gauss(0.17, 0.04))
            self._next_syl = self._t + self._syl_interval
            self._burst_env = min(1.0, self._burst_env + max(0.0, self._rng.gauss(0.55, 0.18)))
            self._onsets.append(self._t)

        if self._acc < self._update_period:
            return dict(self._held)

        self._acc -= self._update_period

        # -- One 10 Hz analysis update ---------------------------------------
        a_fast = 0.6   # per 100ms envelope
        a_slow = 0.25

        self._speaking = self._speaking * (1 - a_fast) + t_speaking * a_fast
        self._energy   = self._energy   * (1 - a_slow) + t_energy   * a_slow
        self._pitch    = self._pitch    * (1 - a_slow) + t_pitch    * a_slow

        sp = self._speaking

        if sp > 0.15:
            intonation = (
                0.07 * math.sin(2 * math.pi * 0.55 * self._t)
                + 0.03 * math.sin(2 * math.pi * 2.20 * self._t + 0.5)
            )
            pitch_norm  = float(np.clip(self._pitch + intonation, 0.0, 1.0))
            energy_norm = float(np.clip(self._energy * sp + self._burst_env * 0.25, 0.0, 1.0))
        else:
            pitch_norm  = float(np.clip(self._pitch + self._rng.gauss(0, 0.01), 0.0, 1.0))
            energy_norm = float(np.clip(self._energy * sp + abs(self._rng.gauss(0, 0.015)), 0.0, 1.0))

        self._pitch_hist.append(pitch_norm)
        self._energy_hist.append(energy_norm)

        # Live definition: (newest - oldest) over the history deque, scaled 3.0.
        def delta(h: deque) -> float:
            if len(h) < 3:
                return 0.0
            return float(np.clip((h[-1] - h[0]) * PROSODY_DELTA_SCALE, -1.0, 1.0))

        # Live: energy onsets counted over the recent window / 18.0
        recent = sum(1 for ts in self._onsets if self._t - ts < 2.0)
        speech_rate = float(np.clip(recent / 18.0, 0.0, 1.0))

        # Live VAD is a hard threshold on absolute energy, giving a binary flag.
        is_speaking = 1.0 if energy_norm > VAD_ENERGY_THRESHOLD else 0.0

        self._held = {
            "PitchNorm":   pitch_norm,
            "PitchDelta":  delta(self._pitch_hist),
            "EnergyNorm":  energy_norm,
            "EnergyDelta": delta(self._energy_hist),
            "SpeechRate":  speech_rate,
            "IsSpeaking":  is_speaking,
        }
        return dict(self._held)


# ---------------------------------------------------------------------------
# Brow ground-truth model
# ---------------------------------------------------------------------------

class BrowGroundTruth:
    """
    Produces the ground-truth brow pose, independent of RuleBasedEstimator.

    Components:
      1. State pose, eased in over the state's onset then HELD
      2. Speech-emphasis brow flashes tied to syllabic energy bursts
      3. Subject expressivity gain, resting offset, and L/R asymmetry
      4. Brow-muscle dynamics (critically damped follower) so targets are
         temporally coherent rather than piecewise-linear
    """

    # Frontalis responds fast; corrugator (furrow) is a little slower.
    OMEGA_RAISE = 2.0 * math.pi * 6.0
    OMEGA_LOWER = 2.0 * math.pi * 4.0

    def __init__(self, profile: SubjectProfile, fps: float, rng: random.Random):
        self._p = profile
        self._dt = 1.0 / fps
        self._rng = rng
        self._pos = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)
        self._vel = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)

        omega = np.full(NUM_BROW_OUTPUTS, self.OMEGA_RAISE, dtype=np.float32)
        for au in ("BrowLowererLeft", "BrowLowererRight", "BrowPinchLeft", "BrowPinchRight"):
            omega[OUTPUT_INDEX[au]] = self.OMEGA_LOWER
        self._omega = omega

        self._raise_idx = np.array(
            [OUTPUT_INDEX[a] for a in
             ("BrowInnerUpLeft", "BrowInnerUpRight", "BrowOuterUpLeft", "BrowOuterUpRight")],
            dtype=np.int64,
        )
        self._left_idx = np.array(
            [OUTPUT_INDEX[a] for a in BROW_OUTPUTS if a.endswith("Left")], dtype=np.int64
        )
        self._right_idx = np.array(
            [OUTPUT_INDEX[a] for a in BROW_OUTPUTS if a.endswith("Right")], dtype=np.int64
        )

    def step(self, state_pose: np.ndarray, burst_env: float) -> np.ndarray:
        p = self._p
        target = state_pose.astype(np.float32).copy()

        # Speech emphasis flash — real brow flashes track pitch accents.
        if burst_env > 0.01:
            target[self._raise_idx] += burst_env * 0.22 * p.flash_gain

        # Subject expressivity and resting brow height.
        target *= p.expressivity
        target[self._raise_idx] += p.brow_neutral

        # Left/right asymmetry — nobody is perfectly bilateral, and without
        # this the model can never learn to drive the two sides independently.
        target[self._left_idx]  *= (1.0 + p.asym_gain)
        target[self._right_idx] *= (1.0 - p.asym_gain)
        target[self._left_idx]  += p.asym_offset
        target[self._right_idx] -= p.asym_offset

        np.clip(target, 0.0, 1.0, out=target)

        # Muscle dynamics (critically damped, sub-stepped for stability).
        k = self._omega * self._omega
        c = 2.0 * self._omega
        n_sub = 2
        dt_sub = self._dt / n_sub
        for _ in range(n_sub):
            accel = k * (target - self._pos) - c * self._vel
            self._vel += accel * dt_sub
            self._pos += self._vel * dt_sub

        railed = (self._pos < 0.0) | (self._pos > 1.0)
        if railed.any():
            np.clip(self._pos, 0.0, 1.0, out=self._pos)
            self._vel[railed] = 0.0

        return self._pos.copy()


# ---------------------------------------------------------------------------
# Tracker realism
# ---------------------------------------------------------------------------

class TrackerRealism:
    """
    Applies sensor artefacts that real VRCFT data has and clean synthetic data
    does not: per-frame noise, value quantisation, and brief tracking stalls
    where the previous frame is repeated.
    """

    QUANT_STEPS = 255.0

    def __init__(self, profile: SubjectProfile, rng: random.Random):
        self._p = profile
        self._rng = rng
        self._np_rng = np.random.default_rng(rng.randrange(2 ** 32))
        self._stall_frames = 0
        self._last: np.ndarray | None = None

        # Only the tracker-sourced features stall/quantise; head pose comes from
        # a separate device and prosody from the audio thread.
        from data.schema import EYE_FEATURES, FACE_FEATURES
        self._tracker_idx = np.array(
            [INPUT_INDEX[n] for n in EYE_FEATURES + FACE_FEATURES], dtype=np.int64
        )

    def apply(self, vec: np.ndarray) -> np.ndarray:
        out = vec.copy()

        if self._stall_frames > 0 and self._last is not None:
            # Tracker stall: eye/face freeze on the last good sample.
            out[self._tracker_idx] = self._last[self._tracker_idx]
            self._stall_frames -= 1
        else:
            if self._rng.random() < self._p.dropout_rate:
                self._stall_frames = self._rng.randint(2, 14)

            noise = self._np_rng.normal(
                0.0, self._p.tracker_noise, size=self._tracker_idx.shape
            ).astype(np.float32)
            out[self._tracker_idx] += noise
            out[self._tracker_idx] = (
                np.round(out[self._tracker_idx] * self.QUANT_STEPS) / self.QUANT_STEPS
            )

        np.clip(out, FEATURE_LO, FEATURE_HI, out=out)
        self._last = out.copy()
        return out


# ---------------------------------------------------------------------------
# Session generator
# ---------------------------------------------------------------------------

def generate_session(
    n_frames: int = 2700,
    fps: float = 90.0,
    session_id: str = "",
    noise_scale: float = 0.03,
    seed: int | None = None,
) -> list[BrowFrame]:
    """Generate one synthetic session with independent brow ground truth."""
    rng = random.Random(seed)
    profile = SubjectProfile.sample(rng)

    head_sim    = HeadMotionSimulator(fps)
    prosody_sim = ProsodySimulator(fps, rng)
    blinks      = BlinkGenerator(profile, fps, rng)
    brow_gt     = BrowGroundTruth(profile, fps, rng)
    realism     = TrackerRealism(profile, rng)

    dt = 1.0 / fps

    current_state = "neutral"
    current_vec   = state_to_vector(current_state, noise_scale, rng)
    current_brow  = state_to_brow(current_state)
    target_state  = current_state
    target_vec    = current_vec.copy()
    target_brow   = current_brow.copy()

    segment_start = 0
    segment_len   = rng.randint(*STATE_DURATIONS[current_state])
    onset_len     = 1

    # Audio pipeline latency: prosody features arrive N frames after the face
    # movement that produced them.
    prosody_delay: deque = deque(maxlen=max(1, profile.prosody_lag_frames + 1))

    frames: list[BrowFrame] = []
    prev_vec: np.ndarray | None = None
    t_sec = 0.0

    def gf(vec: np.ndarray, name: str) -> float:
        idx = INPUT_INDEX.get(name)
        return float(vec[idx]) if idx is not None else 0.0

    for i in range(n_frames):
        # -- State machine: onset ramp, then HOLD ----------------------------
        if i - segment_start >= segment_len:
            current_state = target_state
            current_vec   = target_vec.copy()
            current_brow  = target_brow.copy()

            target_state = sample_next_state(current_state, rng)
            target_vec   = state_to_vector(target_state, noise_scale, rng)
            target_brow  = state_to_brow(target_state)

            segment_start = i
            segment_len   = rng.randint(*STATE_DURATIONS.get(target_state, (60, 180)))
            lo, hi        = STATE_ONSET_SECS.get(target_state, DEFAULT_ONSET_SECS)
            onset_len     = max(1, int(rng.uniform(lo, hi) * fps))
            onset_len     = min(onset_len, segment_len)

        t_onset = smoothstep((i - segment_start) / onset_len)
        interp     = current_vec + (target_vec - current_vec) * t_onset
        brow_pose  = current_brow + (target_brow - current_brow) * t_onset

        # -- Subject baseline lid aperture ------------------------------------
        for side in ("Left", "Right"):
            idx = INPUT_INDEX[f"EyeOpeness{side}"]
            interp[idx] = float(np.clip(
                interp[idx] + (profile.eye_open_baseline - 0.65), 0.0, 1.0
            ))

        # -- Blink overlay ----------------------------------------------------
        closure = blinks.step(dt)
        if closure > 0.0:
            for side in ("Left", "Right"):
                oi = INPUT_INDEX[f"EyeOpeness{side}"]
                interp[oi] = float(interp[oi] * (1.0 - closure))
                interp[INPUT_INDEX[f"Blink{side}"]] = float(closure)

        # -- Head motion ------------------------------------------------------
        g = profile.head_gain
        head_feats = head_sim.step(
            gf(interp, "HeadPitch") * g, gf(interp, "HeadRoll") * g,
            gf(interp, "HeadYaw") * g,
            gf(interp, "HeadY") * g,     gf(interp, "HeadZ") * g,
        )
        for name, val in head_feats.items():
            interp[INPUT_INDEX[name]] = float(val)

        # -- Prosody (10 Hz, held, then delayed by audio latency) -------------
        prosody_feats = prosody_sim.step(
            gf(interp, "PitchNorm"), gf(interp, "EnergyNorm"), gf(interp, "IsSpeaking")
        )
        prosody_delay.append(prosody_feats)
        delayed = prosody_delay[0]
        for name, val in delayed.items():
            interp[INPUT_INDEX[name]] = float(val)

        # -- Sensor artefacts --------------------------------------------------
        interp = realism.apply(interp)

        # -- Delta features (identical definition to server.inject_frame_deltas)
        if prev_vec is not None:
            for a, b in (
                ("EyeOpenessDeltaLeft",  "EyeOpenessLeft"),
                ("EyeOpenessDeltaRight", "EyeOpenessRight"),
                ("JawOpenDelta",         "JawOpen"),
                ("PitchDelta2",          "PitchDelta"),
                ("EnergyDelta2",         "EnergyDelta"),
            ):
                interp[INPUT_INDEX[a]] = float(np.clip(
                    interp[INPUT_INDEX[b]] - prev_vec[INPUT_INDEX[b]], -1.0, 1.0
                ))

        # -- Ground-truth brow -------------------------------------------------
        targets = brow_gt.step(brow_pose, prosody_sim.burst_envelope)

        frames.append(BrowFrame(
            timestamp_ms=t_sec * 1000,
            inputs=interp.copy(),
            targets=targets,
            has_labels=True,                      # targets are real, not rule-derived
            session_id=session_id,
            label_source=LABEL_SOURCE_SYNTHETIC,  # ...but procedural, so weighted below 1.0
        ))

        prev_vec = interp
        t_sec += dt

    return frames


def write_session(frames: list[BrowFrame], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for frame in frames:
            f.write(json.dumps(frame.to_dict()) + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Windows consoles default to cp1252 and mangle non-ASCII output.
    for _s in (_sys.stdout, _sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Generate synthetic BrowSync training sessions"
    )
    parser.add_argument("--sessions",  type=int,   default=60)
    parser.add_argument("--frames",    type=int,   default=2700,
                        help="Frames per session at 90fps (default 2700 = 30s)")
    parser.add_argument("--output",    type=Path,  default=Path("data/sessions/train"))
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--noise",     type=float, default=0.03)
    parser.add_argument("--seed",      type=int,   default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    output_train = args.output
    output_val   = args.output.parent / "val"
    n_val        = max(1, int(args.sessions * args.val_split))

    print(f"[BrowSync] Generating {args.sessions} synthetic sessions "
          f"({args.frames} frames each = {args.frames/90:.0f}s)")
    print(f"  Train: {args.sessions - n_val}   Val: {n_val}")
    print("  Ground truth: independent per-state brow poses (NOT rule-derived)")

    au_sum = np.zeros(NUM_BROW_OUTPUTS)
    total_frames = 0

    for i in range(args.sessions):
        sid    = f"synthetic_{uuid.uuid4().hex[:12]}"
        frames = generate_session(
            n_frames=args.frames, session_id=sid,
            noise_scale=args.noise, seed=args.seed + i,
        )
        dest = output_val if i < n_val else output_train
        write_session(frames, dest / f"{sid}.jsonl")

        au_sum += np.stack([f.targets for f in frames]).sum(axis=0)
        total_frames += len(frames)

        if (i + 1) % 10 == 0 or i == args.sessions - 1:
            print(f"  {i+1}/{args.sessions} sessions written...")

    print(f"\n[BrowSync] Done — {total_frames:,} frames.")
    print(f"  Train -> {output_train}")
    print(f"  Val   -> {output_val}")
    print("\n  Mean ground-truth AU activation:")
    for name, mean in zip(BROW_OUTPUTS, au_sum / max(1, total_frames)):
        print(f"    {name:<20} {mean:.4f}")
    print("\nSessions carry label_source='synthetic' and are weighted below "
          "Quest Pro data during training.")
    print("Next: python training/train.py")


if __name__ == "__main__":
    main()
