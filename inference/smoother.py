"""
BrowSync — Output smoother.

Spring-damper per AU output with asymmetric attack/decay.
This is what gives brow animation its natural feel — raw ML output
without smoothing looks twitchy and unnatural.

Each brow AU has:
  - attack_hz:  how fast it rises   (brows raise quickly)
  - decay_hz:   how fast it falls   (brows lower slowly)
  - stiffness:  spring constant     (higher = snappier)
  - damping:    oscillation damping (critically damped by default)

Parameters are overridable at runtime via config.json ("smoother" key).
"""

import json
import logging
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
from data.schema import NUM_BROW_OUTPUTS, BROW_OUTPUTS, OUTPUT_INDEX

log = logging.getLogger("browsync.smoother")


@dataclass
class AUSmootherParams:
    attack_hz: float    # natural frequency when value is rising
    decay_hz: float     # natural frequency when value is falling
    damping: float      # 1.0 = critically damped, <1 = underdamped (bouncy)
    stiffness: float = 0.0   # DEPRECATED — see note below; accepted but ignored

    # `stiffness` used to be the only parameter that had any effect: the old
    # smooth() computed `omega` from attack_hz/decay_hz and then never used it,
    # so the spring constant came from `stiffness` alone and attack/decay were
    # silently dead. The natural frequency is now derived from attack_hz/decay_hz
    # as omega = 2*pi*f, which is what the field names always claimed. The field
    # is kept so existing config.json files keep loading.


# Per-AU tuned parameters
# Brow raises are fast and slightly springy; lowers are slower and critically damped.
#
# NOTE: these frequencies now genuinely control the response. Under the old
# (broken) code every AU had an effective natural frequency of sqrt(stiffness)/2*pi
# — about 1.4 Hz — regardless of what attack_hz said. Brows will feel noticeably
# more responsive; lower attack_hz across the board if you preferred the old feel.
DEFAULT_PARAMS: dict[str, AUSmootherParams] = {
    "BrowInnerUpLeft":   AUSmootherParams(attack_hz=8.0,  decay_hz=3.0,  damping=0.9),
    "BrowInnerUpRight":  AUSmootherParams(attack_hz=8.0,  decay_hz=3.0,  damping=0.9),
    "BrowOuterUpLeft":   AUSmootherParams(attack_hz=7.0,  decay_hz=2.5,  damping=0.85),
    "BrowOuterUpRight":  AUSmootherParams(attack_hz=7.0,  decay_hz=2.5,  damping=0.85),
    "BrowLowererLeft":   AUSmootherParams(attack_hz=5.0,  decay_hz=4.0,  damping=1.0),
    "BrowLowererRight":  AUSmootherParams(attack_hz=5.0,  decay_hz=4.0,  damping=1.0),
    "BrowPinchLeft":     AUSmootherParams(attack_hz=6.0,  decay_hz=3.5,  damping=1.0),
    "BrowPinchRight":    AUSmootherParams(attack_hz=6.0,  decay_hz=3.5,  damping=1.0),
}

# Semi-implicit Euler goes unstable as omega*dt approaches 2. dt is clamped to
# 50ms (20fps) upstream, and 8 Hz at 50ms gives omega*dt = 2.5 — divergent. The
# integrator sub-steps to keep omega*dt under this bound, so behaviour stays
# identical across frame rates and never blows up during a frame-rate hitch.
_MAX_OMEGA_DT = 0.5
_MAX_SUBSTEPS = 16


def load_config_params(config_path: Path = Path("config.json")) -> dict[str, AUSmootherParams]:
    """Load spring-damper params from config.json if present; fall back to defaults."""
    if not config_path.exists():
        return dict(DEFAULT_PARAMS)
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        smoother_cfg = cfg.get("smoother", {})
        params = dict(DEFAULT_PARAMS)
        legacy_stiffness_seen = False
        for au_name, vals in smoother_cfg.items():
            if not isinstance(vals, dict) or au_name not in DEFAULT_PARAMS:
                continue
            base = DEFAULT_PARAMS[au_name]
            if "stiffness" in vals:
                legacy_stiffness_seen = True
            params[au_name] = AUSmootherParams(
                attack_hz=float(vals.get("attack_hz", base.attack_hz)),
                decay_hz=float(vals.get("decay_hz", base.decay_hz)),
                damping=float(vals.get("damping", base.damping)),
            )
        if legacy_stiffness_seen:
            log.warning(
                "[Smoother] config.json sets 'stiffness', which is deprecated and "
                "ignored. Response is now derived from attack_hz/decay_hz — tune "
                "those instead."
            )
        log.info(f"[Smoother] Loaded spring-damper params from {config_path}")
        return params
    except Exception as e:
        log.warning(f"[Smoother] Config load failed: {e}. Using defaults.")
        return dict(DEFAULT_PARAMS)


class BrowSmoother:
    """
    Per-AU second-order spring-damper smoother.
    Maintains velocity state between frames for physically plausible motion.
    """

    def __init__(self, params: dict[str, AUSmootherParams] = None, config_path: Path = Path("config.json")):
        self.params = params if params is not None else load_config_params(config_path)
        self._positions = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)
        self._velocities = np.zeros(NUM_BROW_OUTPUTS, dtype=np.float32)
        self._rebuild_coefficients()

    def _rebuild_coefficients(self):
        """Precompute per-AU angular frequencies so smooth() stays allocation-free."""
        fallback = AUSmootherParams(attack_hz=6.0, decay_hz=3.0, damping=1.0)
        attack, decay, damping = [], [], []
        for name in BROW_OUTPUTS:
            p = self.params.get(name, fallback)
            attack.append(2.0 * np.pi * p.attack_hz)
            decay.append(2.0 * np.pi * p.decay_hz)
            damping.append(p.damping)
        self._omega_attack = np.array(attack,  dtype=np.float32)
        self._omega_decay  = np.array(decay,   dtype=np.float32)
        self._damping      = np.array(damping, dtype=np.float32)
        self._omega_max    = float(max(self._omega_attack.max(), self._omega_decay.max()))

    def smooth(self, target: np.ndarray, dt: float) -> np.ndarray:
        """
        Step the spring-damper toward target.

        target: (NUM_BROW_OUTPUTS,) desired AU values
        dt: time since last call in seconds
        returns: smoothed AU values

        The spring constant is omega**2 and the damping coefficient is
        2*zeta*omega, so attack_hz/decay_hz are true natural frequencies:
        an AU with attack_hz=8 reaches its target in roughly 1/8 s.
        """
        dt = float(np.clip(dt, 0.001, 0.05))   # clamp to sane range (20fps min)

        # Direction is evaluated once per frame, not per sub-step, so an AU
        # cannot chatter between the attack and decay constants mid-frame.
        omega = np.where(
            target > self._positions, self._omega_attack, self._omega_decay
        )

        n_sub = int(np.ceil(self._omega_max * dt / _MAX_OMEGA_DT))
        n_sub = min(max(n_sub, 1), _MAX_SUBSTEPS)
        dt_sub = dt / n_sub

        k = omega * omega                       # spring constant
        c = 2.0 * self._damping * omega         # damping coefficient

        for _ in range(n_sub):
            acceleration = k * (target - self._positions) - c * self._velocities
            self._velocities += acceleration * dt_sub
            self._positions  += self._velocities * dt_sub

        # Clamp the integrator state, not just the returned value. Letting the
        # position integrate past the rails builds up windup that has to unwind
        # before the AU visibly responds again. Velocity is zeroed wherever the
        # position is pinned so the AU releases the rail the instant the target
        # moves back inside range.
        railed = (self._positions < 0.0) | (self._positions > 1.0)
        if railed.any():
            np.clip(self._positions, 0.0, 1.0, out=self._positions)
            self._velocities[railed] = 0.0

        return self._positions.copy()

    def reset(self):
        self._positions[:] = 0.0
        self._velocities[:] = 0.0

    def reset_to(self, values: np.ndarray):
        """Snap to a specific state without interpolation (e.g. on avatar load)."""
        self._positions[:] = np.clip(values, 0.0, 1.0)
        self._velocities[:] = 0.0
