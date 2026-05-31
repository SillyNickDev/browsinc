"""
BrowSync — Synthetic session generator (full-input edition).

Generates procedurally plausible training sessions covering all 52 input features
so the model learns to use microphone prosody and head motion data, not just the
eye/face tracking it was originally trained on.

Three systems run in parallel for each session:

  1. Expression state machine  — drives eye + lower face features
     Blends between named conversational archetypes (neutral, talking, surprise …)
     with realistic transition timing. Same Markov chain structure as before.

  2. HeadMotionSimulator — drives all 11 HEAD_MOTION_FEATURES
     Spring-damper (K=16, critically damped) tracking the state machine's head
     intent. Produces continuous position, velocity, and acceleration features
     with physically plausible dynamics.  No hard jumps or impossible velocities.

  3. ProsodySimulator — drives all 6 PROSODY_FEATURES + 2 DELTA_FEATURES
     Models speech dynamics: syllabic energy bursts (~5-6/s), intonation contours,
     voice-activity envelope.  Computes first and second derivatives so PitchDelta,
     EnergyDelta, PitchDelta2, and EnergyDelta2 are all meaningful.

Bug fixed: previous generator clipped HeadPitch / HeadRoll to [0,1] —
head motion features live in [-1,1] so HeadPitch=-0.20 (concentration) was
silently zeroed. Fixed in state_to_vector().

Usage:
    python data/synthetic/generate_synthetic.py --sessions 60 --frames 2700
    # 60 sessions × 2700 frames = 60 × 30 seconds at 90fps
"""

import argparse
import json
import math
import random
import uuid
from collections import deque
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data.schema import (
    BrowFrame, INPUT_INDEX, NUM_INPUTS, NUM_BROW_OUTPUTS,
    HEAD_MOTION_FEATURES,
)
from inference.rules import RuleBasedEstimator


_HEAD_FEAT_SET = set(HEAD_MOTION_FEATURES)


# ---------------------------------------------------------------------------
# Expression state catalogue
# Each state is a dict of {feature_name: target_value} for key features.
# Features not listed default to 0.0.
# Head features use the full [-1,1] range (up/right/back = positive).
# Prosody features are targets for the ProsodySimulator (0-1).
# ---------------------------------------------------------------------------

EXPRESSION_STATES = {
    "neutral": {
        "EyeOpenessLeft": 0.65, "EyeOpenessRight": 0.65,
    },
    "smile_soft": {
        "EyeOpenessLeft": 0.70, "EyeOpenessRight": 0.70,
        "LipCornerPullLeft": 0.55, "LipCornerPullRight": 0.55,
        "CheekRaiserLeft": 0.35, "CheekRaiserRight": 0.35,
    },
    "smile_big": {
        "EyeOpenessLeft": 0.75, "EyeOpenessRight": 0.75,
        "LipCornerPullLeft": 0.85, "LipCornerPullRight": 0.85,
        "CheekRaiserLeft": 0.70, "CheekRaiserRight": 0.70,
        "MouthOpen": 0.30,
    },
    "surprise": {
        "EyeOpenessLeft": 0.95, "EyeOpenessRight": 0.95,
        "EyeWideLeft": 0.80, "EyeWideRight": 0.80,
        "JawOpen": 0.60, "MouthOpen": 0.55,
        # Head snaps back/up slightly
        "HeadPitch": 0.15,
        "HeadY": 0.06,
        "EnergyNorm": 0.60,
    },
    "question": {
        "EyeOpenessLeft": 0.72, "EyeOpenessRight": 0.72,
        "HeadRoll": 0.28,
        "HeadPitch": 0.08,
        "PitchDelta": 0.50,   # rising intonation hint
        "IsSpeaking": 1.0,
        "EnergyNorm": 0.55, "PitchNorm": 0.60,
    },
    "concentration": {
        "EyeOpenessLeft": 0.55, "EyeOpenessRight": 0.55,
        "EyeSquintLeft": 0.30, "EyeSquintRight": 0.30,
        "LipCornerDepressorLeft": 0.20, "LipCornerDepressorRight": 0.20,
        "HeadPitch": -0.20,   # slight downward tilt — was BUGGED (clipped to 0) before
    },
    "frown": {
        "EyeOpenessLeft": 0.60, "EyeOpenessRight": 0.60,
        "EyeSquintLeft": 0.25, "EyeSquintRight": 0.25,
        "LipCornerDepressorLeft": 0.55, "LipCornerDepressorRight": 0.55,
        "LipStretchLeft": 0.20, "LipStretchRight": 0.20,
        "EmotionValence": -0.60, "EmotionArousal": 0.40, "EmotionConfidence": 0.70,
    },
    "talking_neutral": {
        "EyeOpenessLeft": 0.68, "EyeOpenessRight": 0.68,
        "JawOpen": 0.25, "MouthOpen": 0.30,
        "IsSpeaking": 1.0, "EnergyNorm": 0.55, "PitchNorm": 0.50,
    },
    "talking_animated": {
        "EyeOpenessLeft": 0.75, "EyeOpenessRight": 0.75,
        "LipCornerPullLeft": 0.30, "LipCornerPullRight": 0.30,
        "JawOpen": 0.35, "MouthOpen": 0.40,
        "IsSpeaking": 1.0, "EnergyNorm": 0.75, "PitchNorm": 0.62,
        "PitchDelta": 0.25,
        "EmotionArousal": 0.55, "EmotionConfidence": 0.65,
    },
    "listening": {
        "EyeOpenessLeft": 0.67, "EyeOpenessRight": 0.67,
        "HeadRoll": 0.10,
        "IsSpeaking": 0.0,
    },
    "head_tilt_curiosity": {
        "EyeOpenessLeft": 0.70, "EyeOpenessRight": 0.70,
        "HeadRoll": 0.48,
        "HeadPitch": 0.05,
    },
    "nod_agreement": {
        "EyeOpenessLeft": 0.67, "EyeOpenessRight": 0.67,
        "HeadPitch": 0.20,  # simulator spring will produce velocity/accel naturally
    },
    "blink": {
        "EyeOpenessLeft": 0.05, "EyeOpenessRight": 0.05,
        "BlinkLeft": 1.0, "BlinkRight": 1.0,
    },
    # --- New states that exercise head+mic paths more thoroughly ---
    "whisper": {
        "EyeOpenessLeft": 0.63, "EyeOpenessRight": 0.63,
        "JawOpen": 0.10,
        "IsSpeaking": 1.0, "EnergyNorm": 0.18, "PitchNorm": 0.45,
    },
    "excited": {
        "EyeOpenessLeft": 0.80, "EyeOpenessRight": 0.80,
        "EyeWideLeft": 0.30, "EyeWideRight": 0.30,
        "LipCornerPullLeft": 0.45, "LipCornerPullRight": 0.45,
        "JawOpen": 0.28,
        "IsSpeaking": 1.0, "EnergyNorm": 0.85, "PitchNorm": 0.72,
        "PitchDelta": 0.35,
        "EmotionArousal": 0.80, "EmotionValence": 0.60, "EmotionConfidence": 0.80,
        "HeadPitch": 0.08,
    },
    "pensive": {
        "EyeOpenessLeft": 0.55, "EyeOpenessRight": 0.55,
        "GazeVerticalLeft": -0.20, "GazeVerticalRight": -0.20,
        "IsSpeaking": 0.0, "EnergyNorm": 0.05,
        "HeadPitch": -0.12,
        "HeadZ": -0.08,   # slight forward lean
    },
    "recoil_surprise": {
        # Backward head snap — exercises HeadZ and HeadYAccel
        "EyeOpenessLeft": 0.90, "EyeOpenessRight": 0.90,
        "EyeWideLeft": 0.60, "EyeWideRight": 0.60,
        "HeadZ": 0.25,   # backward
        "HeadY": -0.08,  # head drops slightly
        "EnergyNorm": 0.40,
    },
}

# Transition weights — how likely each state is to follow in conversation
STATE_TRANSITIONS = {
    "neutral":             {"talking_neutral": 0.25, "smile_soft": 0.12, "listening": 0.18, "head_tilt_curiosity": 0.08, "neutral": 0.12, "concentration": 0.08, "pensive": 0.08, "blink": 0.09},
    "talking_neutral":     {"talking_animated": 0.22, "neutral": 0.18, "question": 0.14, "smile_soft": 0.12, "talking_neutral": 0.12, "whisper": 0.08, "blink": 0.08, "excited": 0.06},
    "talking_animated":    {"talking_neutral": 0.27, "smile_big": 0.14, "question": 0.13, "surprise": 0.08, "talking_animated": 0.15, "blink": 0.08, "excited": 0.10, "recoil_surprise": 0.05},
    "smile_soft":          {"smile_big": 0.18, "talking_animated": 0.20, "neutral": 0.30, "listening": 0.15, "smile_soft": 0.17},
    "smile_big":           {"smile_soft": 0.38, "talking_animated": 0.22, "neutral": 0.25, "smile_big": 0.15},
    "surprise":            {"neutral": 0.28, "talking_animated": 0.28, "smile_soft": 0.18, "question": 0.18, "recoil_surprise": 0.08},
    "question":            {"talking_neutral": 0.28, "listening": 0.23, "neutral": 0.20, "head_tilt_curiosity": 0.17, "question": 0.12},
    "concentration":       {"neutral": 0.33, "frown": 0.18, "talking_neutral": 0.23, "concentration": 0.18, "pensive": 0.08},
    "frown":               {"neutral": 0.33, "concentration": 0.23, "talking_neutral": 0.23, "frown": 0.12, "pensive": 0.09},
    "listening":           {"neutral": 0.28, "nod_agreement": 0.20, "head_tilt_curiosity": 0.20, "talking_neutral": 0.20, "listening": 0.12},
    "head_tilt_curiosity": {"listening": 0.28, "neutral": 0.28, "question": 0.25, "head_tilt_curiosity": 0.12, "smile_soft": 0.07},
    "nod_agreement":       {"listening": 0.40, "neutral": 0.33, "talking_neutral": 0.27},
    "blink":               {"talking_neutral": 0.28, "neutral": 0.28, "listening": 0.20, "talking_animated": 0.24},
    "whisper":             {"talking_neutral": 0.35, "neutral": 0.30, "listening": 0.20, "smile_soft": 0.15},
    "excited":             {"talking_animated": 0.30, "smile_big": 0.20, "talking_neutral": 0.25, "neutral": 0.15, "surprise": 0.10},
    "pensive":             {"neutral": 0.40, "concentration": 0.25, "listening": 0.20, "talking_neutral": 0.15},
    "recoil_surprise":     {"surprise": 0.40, "neutral": 0.35, "talking_animated": 0.25},
}

# Typical duration range for each state (frames at 90fps)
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
    "blink":               (4,    10),
    "whisper":             (60,  180),
    "excited":             (45,  180),
    "pensive":             (90,  300),
    "recoil_surprise":     (10,   30),
}


def sample_next_state(current: str) -> str:
    transitions = STATE_TRANSITIONS.get(current, {"neutral": 1.0})
    states  = list(transitions.keys())
    weights = list(transitions.values())
    return random.choices(states, weights=weights, k=1)[0]


def state_to_vector(state_name: str, noise_scale: float = 0.03) -> np.ndarray:
    """
    Convert a named state to a full feature vector with optional noise.
    Head motion features are clipped to [-1, 1]; all others to [0, 1].
    """
    vec = np.zeros(NUM_INPUTS, dtype=np.float32)
    state = EXPRESSION_STATES.get(state_name, {})
    for feat, val in state.items():
        idx = INPUT_INDEX.get(feat)
        if idx is None:
            continue
        noisy = val + random.gauss(0, noise_scale)
        lo = -1.0 if feat in _HEAD_FEAT_SET else 0.0
        vec[idx] = float(np.clip(noisy, lo, 1.0))
    return vec


def interpolate(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Smooth interpolation using a cubic ease curve (smoothstep)."""
    t_s = t * t * (3.0 - 2.0 * t)
    return a + (b - a) * t_s


def add_micro_variation(vec: np.ndarray, t: float, freq: float = 0.3) -> np.ndarray:
    """Add subtle sinusoidal variation to eye openness to prevent static frames."""
    result = vec.copy()
    variation = math.sin(2 * math.pi * freq * t) * 0.015
    for feat in ("EyeOpenessLeft", "EyeOpenessRight"):
        idx = INPUT_INDEX.get(feat)
        if idx is not None:
            result[idx] = float(np.clip(result[idx] + variation, 0.0, 1.0))
    return result


# ---------------------------------------------------------------------------
# Head motion physics simulator
# ---------------------------------------------------------------------------

class HeadMotionSimulator:
    """
    Second-order spring-damper that tracks state-machine head intent and
    produces all 11 HEAD_MOTION_FEATURES with realistic dynamics.

    Position features (HeadPitch/Roll/Yaw/Y/Z) follow a critically-damped
    spring (ω₀ ≈ 4 rad/s → ~250ms natural rise time).
    Velocity and acceleration are derived analytically from the spring state.

    Output scaling matches inference/head_motion.py exactly:
      HeadPitchVel is in units of PITCH_RANGE_DEG / ROT_VEL_RANGE = 45/180 = 0.25
      per normalised-position-per-second of spring velocity, etc.
    """

    K = 16.0   # spring stiffness  (ω₀² = 16, ω₀ = 4 rad/s)
    B = 8.0    # critical damping  (2 × √K × ζ, ζ = 1)

    def __init__(self, fps: float = 90.0):
        self._dt = 1.0 / fps
        self._pitch = self._roll = self._yaw = 0.0
        self._head_y = self._head_z = 0.0
        self._vp = self._vr = self._vy = 0.0
        self._vty = self._vtz = 0.0

    def reset(self):
        self._pitch = self._roll = self._yaw = 0.0
        self._head_y = self._head_z = 0.0
        self._vp = self._vr = self._vy = 0.0
        self._vty = self._vtz = 0.0

    def step(self,
             t_pitch: float, t_roll: float, t_yaw: float,
             t_head_y: float, t_head_z: float) -> dict:

        dt = self._dt

        def spring(pos, vel, target):
            force  = self.K * (target - pos) - self.B * vel
            vel_n  = vel + force * dt
            pos_n  = pos + vel_n * dt
            return pos_n, vel_n

        vp_prev  = self._vp
        vty_prev = self._vty

        self._pitch,  self._vp  = spring(self._pitch,  self._vp,  t_pitch)
        self._roll,   self._vr  = spring(self._roll,   self._vr,  t_roll)
        self._yaw,    self._vy  = spring(self._yaw,    self._vy,  t_yaw)
        self._head_y, self._vty = spring(self._head_y, self._vty, t_head_y)
        self._head_z, self._vtz = spring(self._head_z, self._vtz, t_head_z)

        # Acceleration from velocity change over one timestep
        pitch_accel  = (self._vp  - vp_prev)  / dt
        head_y_accel = (self._vty - vty_prev) / dt

        # Velocity scaling (see module docstring)
        #   sim_vel is in normalised_pos/sec
        #   Python head tracker normalises: vel_degs/sec = sim_vel × axis_range_deg
        #   Then divides by ROT_VEL_RANGE=180.  Final: sim_vel × (axis_range / 180)
        #   Pitch: ×(45/180)=0.250   Roll: ×(30/180)=0.167   Yaw: ×(60/180)=0.333
        #   HeadY: ×(0.30/0.50)=0.60  (position range / vel range)
        #
        # Acceleration scaling:
        #   Pitch accel: sim_accel × (45/600)=0.075   HeadY: ×(0.30/2.0)=0.150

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
    Simulates microphone prosody features with realistic speech dynamics.

    Models:
      - Smooth voice-activity onset/offset (no hard frame cuts)
      - Syllabic energy bursts at ~5-6 per second
      - Intonation contours: gentle sinusoidal pitch drift + rising/falling hints
      - First and second derivatives for PitchDelta, EnergyDelta, PitchDelta2, EnergyDelta2
    """

    def __init__(self, fps: float = 90.0):
        self._dt   = 1.0 / fps
        self._t    = 0.0
        self._pitch   = 0.50
        self._energy  = 0.0
        self._speaking = 0.0
        self._next_syl = 0.0
        self._syl_interval = 0.17
        self._pitch_hist:  deque = deque(maxlen=5)
        self._energy_hist: deque = deque(maxlen=5)

    def reset(self):
        self._t = 0.0
        self._pitch = 0.50
        self._energy = 0.0
        self._speaking = 0.0
        self._next_syl = 0.0
        self._pitch_hist.clear()
        self._energy_hist.clear()

    def step(self,
             t_pitch: float, t_energy: float, t_speaking: float,
             t_pitch_delta: float = 0.0) -> dict:

        dt = self._dt
        a_fast = min(1.0, dt * 10.0)   # ~100ms envelope
        a_slow = min(1.0, dt * 3.0)    # ~333ms pitch drift

        self._speaking = self._speaking * (1 - a_fast) + t_speaking * a_fast
        self._energy   = self._energy   * (1 - a_slow) + t_energy   * a_slow
        self._pitch    = self._pitch    * (1 - a_slow) + t_pitch    * a_slow

        sp = self._speaking

        if sp > 0.15:
            # Natural intonation: slow drift + faster jitter
            intonation = (
                0.07 * math.sin(2 * math.pi * 0.55 * self._t) +
                0.03 * math.sin(2 * math.pi * 2.20 * self._t + 0.5)
            )
            # Rising-intonation hint (question state)
            if t_pitch_delta > 0.25:
                intonation += 0.05 * math.sin(2 * math.pi * 0.22 * self._t)

            actual_pitch = float(np.clip(self._pitch + intonation, 0.0, 1.0))

            # Syllabic burst
            burst = 0.0
            if self._t >= self._next_syl:
                self._syl_interval = max(0.08, random.gauss(0.17, 0.04))
                self._next_syl = self._t + self._syl_interval
                burst = max(0.0, random.gauss(0.14, 0.05))

            actual_energy  = float(np.clip(self._energy * sp + burst, 0.0, 1.0))
            speech_rate    = float(np.clip(1.0 / (self._syl_interval * 6.0), 0.0, 1.0))
        else:
            # Quiet: ambient noise floor
            actual_pitch  = float(np.clip(self._pitch + random.gauss(0, 0.01), 0.0, 1.0))
            actual_energy = float(np.clip(self._energy * sp + abs(random.gauss(0, 0.015)), 0.0, 1.0))
            speech_rate   = 0.0

        self._pitch_hist.append(actual_pitch)
        self._energy_hist.append(actual_energy)

        def d1(h):
            if len(h) < 2: return 0.0
            return float(np.clip((h[-1] - h[-2]) * 9.0, -1.0, 1.0))

        def d2(h):
            if len(h) < 3: return 0.0
            return float(np.clip((h[-1] - 2*h[-2] + h[-3]) * 80.0, -1.0, 1.0))

        self._t += dt

        return {
            # PROSODY_FEATURES
            "PitchNorm":   actual_pitch,
            "PitchDelta":  d1(self._pitch_hist),
            "EnergyNorm":  actual_energy,
            "EnergyDelta": d1(self._energy_hist),
            "SpeechRate":  speech_rate,
            "IsSpeaking":  float(np.clip(sp, 0.0, 1.0)),
            # DELTA_FEATURES (second derivatives)
            "PitchDelta2":  d2(self._pitch_hist),
            "EnergyDelta2": d2(self._energy_hist),
        }


# ---------------------------------------------------------------------------
# Session generator
# ---------------------------------------------------------------------------

def generate_session(
    n_frames: int = 2700,
    fps: float = 90.0,
    session_id: str = "",
    noise_scale: float = 0.03,
) -> list[BrowFrame]:
    """
    Generate one synthetic session of n_frames frames.

    Data flow per frame:
      1. State machine interpolates eye/face targets
      2. HeadMotionSimulator steps toward head target → 11 head features
      3. ProsodySimulator steps toward prosody target → 6+2 features
      4. Eye deltas computed from consecutive frames
      5. Rule estimator labels the frame (all 52 features now populated)
    """
    rule_est   = RuleBasedEstimator()
    head_sim   = HeadMotionSimulator(fps)
    prosody_sim = ProsodySimulator(fps)
    dt = 1.0 / fps

    # State machine init
    current_state = "neutral"
    current_vec   = state_to_vector(current_state, noise_scale)
    target_state  = sample_next_state(current_state)
    target_vec    = state_to_vector(target_state, noise_scale)

    dur_min, dur_max = STATE_DURATIONS[current_state]
    transition_end   = random.randint(dur_min, dur_max)
    transition_start = 0

    frames: list[BrowFrame] = []
    t_sec = 0.0

    def gf(vec: np.ndarray, name: str) -> float:
        idx = INPUT_INDEX.get(name)
        return float(vec[idx]) if idx is not None else 0.0

    for i in range(n_frames):
        # -- State machine update --------------------------------------------
        progress = (i - transition_start) / max(1, transition_end - transition_start)

        if progress >= 1.0:
            current_state = target_state
            current_vec   = target_vec.copy()
            target_state  = sample_next_state(current_state)
            target_vec    = state_to_vector(target_state, noise_scale)
            transition_start = i
            dur_min, dur_max = STATE_DURATIONS.get(target_state, (60, 180))
            transition_end   = i + random.randint(dur_min, dur_max)
            progress = 0.0

        # Interpolated feature vector (eye + face + state-level head/prosody hints)
        interp = interpolate(current_vec, target_vec, progress)
        interp = add_micro_variation(interp, t_sec)

        # -- Head motion simulator -------------------------------------------
        # Extract head position targets from interpolated vector
        head_feats = head_sim.step(
            gf(interp, "HeadPitch"), gf(interp, "HeadRoll"),  gf(interp, "HeadYaw"),
            gf(interp, "HeadY"),     gf(interp, "HeadZ"),
        )
        for name, val in head_feats.items():
            idx = INPUT_INDEX.get(name)
            if idx is not None:
                interp[idx] = float(val)

        # -- Prosody simulator -----------------------------------------------
        prosody_feats = prosody_sim.step(
            gf(interp, "PitchNorm"),  gf(interp, "EnergyNorm"),
            gf(interp, "IsSpeaking"), gf(interp, "PitchDelta"),
        )
        for name, val in prosody_feats.items():
            idx = INPUT_INDEX.get(name)
            if idx is not None:
                interp[idx] = float(val)

        # -- Eye / jaw delta features ----------------------------------------
        if frames:
            prev = frames[-1].inputs
            interp[INPUT_INDEX["EyeOpenessDeltaLeft"]]  = float(np.clip(
                interp[INPUT_INDEX["EyeOpenessLeft"]]  - prev[INPUT_INDEX["EyeOpenessLeft"]],  -1.0, 1.0))
            interp[INPUT_INDEX["EyeOpenessDeltaRight"]] = float(np.clip(
                interp[INPUT_INDEX["EyeOpenessRight"]] - prev[INPUT_INDEX["EyeOpenessRight"]], -1.0, 1.0))
            interp[INPUT_INDEX["JawOpenDelta"]]         = float(np.clip(
                interp[INPUT_INDEX["JawOpen"]]         - prev[INPUT_INDEX["JawOpen"]],         -1.0, 1.0))
        # PitchDelta2 and EnergyDelta2 come from prosody_sim above

        # -- Rule-based pseudo-label ----------------------------------------
        # With all 52 features populated the rule estimator produces
        # better targets than it would with head/prosody = 0.
        frame_tmp = BrowFrame(timestamp_ms=t_sec * 1000, inputs=interp)
        targets   = rule_est.estimate(frame_tmp, dt_seconds=dt)

        frames.append(BrowFrame(
            timestamp_ms=t_sec * 1000,
            inputs=interp.copy(),
            targets=targets,
            has_labels=False,
            session_id=session_id,
        ))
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
    parser = argparse.ArgumentParser(
        description="Generate synthetic BrowSync training sessions (full-input edition)"
    )
    parser.add_argument("--sessions",  type=int,   default=60,
                        help="Number of sessions (default 60)")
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
    print("  Features: eye + face + head motion (11) + mic prosody (8) — all 52 inputs")

    for i in range(args.sessions):
        sid    = f"synthetic_{uuid.uuid4().hex[:12]}"
        frames = generate_session(
            n_frames=args.frames, session_id=sid, noise_scale=args.noise,
        )
        dest = output_val if i < n_val else output_train
        write_session(frames, dest / f"{sid}.jsonl")

        if (i + 1) % 10 == 0 or i == args.sessions - 1:
            print(f"  {i+1}/{args.sessions} sessions written...")

    total = args.sessions * args.frames
    print(f"\n[BrowSync] Done — {total:,} frames.")
    print(f"  Train → {output_train}")
    print(f"  Val   → {output_val}")
    print()
    print("These sessions have has_labels=False (rule-base pseudo-labels).")
    print("The model now sees realistic head motion and mic data during training.")
    print("Next: python training/train.py")


if __name__ == "__main__":
    main()
