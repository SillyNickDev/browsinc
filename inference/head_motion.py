"""
BrowSync — Head motion input layer (OpenVR).

Polls HMD pose from SteamVR at ~90fps using pyopenvr's background-app mode.

Why OpenVR instead of OpenXR:
  SteamVR's OpenXR runtime requires a bound graphics context (D3D11/Vulkan)
  even for headless pose queries — it won't create a session without one.
  OpenVR has an explicit VRApplication_Background init mode that skips the
  graphics context requirement entirely, making it ideal for BrowSync.

The OpenVR 3×4 tracking matrix is converted to a unit quaternion using
Shepperd's numerically stable method, then passed through the same Euler
extraction and calibration pipeline that was used for OpenXR.

Calibration: neutral pose is averaged over the first CALIBRATION_SECONDS
after successful init. All subsequent values are offsets from that neutral.

Install:  pip install openvr
"""

import math
import time
import threading
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger("browsync.headmotion")

# ---------------------------------------------------------------------------
# Normalisation ranges
# ---------------------------------------------------------------------------

PITCH_RANGE_DEG   = 45.0
ROLL_RANGE_DEG    = 30.0
YAW_RANGE_DEG     = 60.0
TRANS_Y_RANGE_M   = 0.30
TRANS_Z_RANGE_M   = 0.30
ROT_VEL_RANGE     = 180.0
TRANS_VEL_RANGE   = 0.50
ROT_ACCEL_RANGE   = 600.0
TRANS_ACCEL_RANGE = 2.0

CALIBRATION_SECONDS    = 2.5
CALIBRATION_MIN_FRAMES = 30

# A valid HMD pose older than this means head tracking is effectively gone
# (headset asleep, removed, or SteamVR lost the device).
POSE_TIMEOUT_SECONDS = 1.0

# Hard ceiling on how long calibration may accumulate before it locks in with
# whatever samples it has. Without this, a tracker delivering valid poses more
# slowly than expected could sit in "calibrating" indefinitely.
CALIBRATION_TIMEOUT_SECONDS = 10.0
DERIVATIVE_WINDOW      = 5


# ---------------------------------------------------------------------------
# HeadMotionFrame — matches HEAD_MOTION_FEATURES order in schema.py
# ---------------------------------------------------------------------------

@dataclass
class HeadMotionFrame:
    pitch:        float = 0.0
    roll:         float = 0.0
    yaw:          float = 0.0
    head_y:       float = 0.0
    head_z:       float = 0.0
    pitch_vel:    float = 0.0
    roll_vel:     float = 0.0
    yaw_vel:      float = 0.0
    head_y_vel:   float = 0.0
    pitch_accel:  float = 0.0
    head_y_accel: float = 0.0

    def to_array(self) -> np.ndarray:
        return np.array([
            self.pitch, self.roll, self.yaw,
            self.head_y, self.head_z,
            self.pitch_vel, self.roll_vel, self.yaw_vel, self.head_y_vel,
            self.pitch_accel, self.head_y_accel,
        ], dtype=np.float32)

    @staticmethod
    def zero() -> "HeadMotionFrame":
        return HeadMotionFrame()


# ---------------------------------------------------------------------------
# Quaternion → Euler (YXZ order, degrees)
# ---------------------------------------------------------------------------

def quat_to_euler_deg(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """
    Convert a unit quaternion to Euler angles in degrees (YXZ / pitch-yaw-roll order).

    OpenXR coordinate system: +X right, +Y up, -Z forward (right-handed).

    Returns (pitch_deg, roll_deg, yaw_deg):
      pitch = rotation around X (nod up/down)
      roll  = rotation around Z (tilt left/right)
      yaw   = rotation around Y (turn left/right)
    """
    # Pitch (X axis) — arcsin of the cross term
    sin_pitch = 2.0 * (w * x - y * z)
    sin_pitch = max(-1.0, min(1.0, sin_pitch))
    pitch_rad = math.asin(sin_pitch)

    cos_pitch = math.cos(pitch_rad)

    if abs(cos_pitch) > 1e-6:
        # Roll (Z axis)
        sin_roll = 2.0 * (w * z + x * y)
        cos_roll = 1.0 - 2.0 * (x * x + z * z)
        roll_rad = math.atan2(sin_roll, cos_roll)

        # Yaw (Y axis)
        sin_yaw = 2.0 * (w * y + x * z)
        cos_yaw = 1.0 - 2.0 * (x * x + y * y)
        yaw_rad = math.atan2(sin_yaw, cos_yaw)
    else:
        # Gimbal lock at ±90° pitch
        roll_rad = math.atan2(2.0 * (w * z - x * y),
                               1.0 - 2.0 * (y * y + z * z))
        yaw_rad = 0.0

    return math.degrees(pitch_rad), math.degrees(roll_rad), math.degrees(yaw_rad)


def normalise(value: float, range_: float) -> float:
    return max(-1.0, min(1.0, value / range_))


def _matrix34_to_quat(m) -> tuple[float, float, float, float]:
    """
    Convert an OpenVR HmdMatrix34_t rotation submatrix to a unit quaternion
    (x, y, z, w) using Shepperd's numerically stable method.

    m is the .m attribute of HmdMatrix34_t, indexed as m[row][col].
    OpenVR and OpenXR share the same right-handed Y-up coordinate system, so
    the resulting quaternion is directly compatible with quat_to_euler_deg.
    """
    r00, r01, r02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
    r10, r11, r12 = float(m[1][0]), float(m[1][1]), float(m[1][2])
    r20, r21, r22 = float(m[2][0]), float(m[2][1]), float(m[2][2])

    trace = r00 + r11 + r22

    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r21 - r12) * s
        y = (r02 - r20) * s
        z = (r10 - r01) * s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-10, 1.0 + r00 - r11 - r22))
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-10, 1.0 + r11 - r00 - r22))
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-10, 1.0 + r22 - r00 - r11))
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s

    return x, y, z, w


# ---------------------------------------------------------------------------
# Rolling derivative
# ---------------------------------------------------------------------------

class RollingDerivative:
    def __init__(self, window: int = DERIVATIVE_WINDOW):
        self._vals:  deque = deque(maxlen=window)
        self._times: deque = deque(maxlen=window)

    def push(self, value: float, t: float) -> tuple[float, float]:
        self._vals.append(value)
        self._times.append(t)
        n = len(self._vals)
        if n < 3:
            return 0.0, 0.0
        dt = self._times[-1] - self._times[0]
        if dt < 1e-6:
            return 0.0, 0.0
        v = list(self._vals)
        t_list = list(self._times)
        vel = (v[-1] - v[0]) / dt
        mid = n // 2
        dt1 = t_list[mid] - t_list[0]
        dt2 = t_list[-1] - t_list[mid]
        if dt1 < 1e-6 or dt2 < 1e-6:
            return vel, 0.0
        vel1 = (v[mid] - v[0]) / dt1
        vel2 = (v[-1] - v[mid]) / dt2
        accel = (vel2 - vel1) / ((dt1 + dt2) * 0.5)
        return vel, accel

    def reset(self):
        self._vals.clear()
        self._times.clear()


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@dataclass
class CalibrationState:
    samples:        list  = field(default_factory=list)
    complete:       bool  = False
    neutral_pitch:  float = 0.0
    neutral_roll:   float = 0.0
    neutral_yaw:    float = 0.0
    neutral_ty:     float = 0.0
    neutral_tz:     float = 0.0

    def add(self, pitch, roll, yaw, ty, tz):
        self.samples.append((pitch, roll, yaw, ty, tz))

    def finalise(self, force: bool = False) -> bool:
        """
        Lock in the neutral pose. Returns False if there are not enough samples
        yet, unless `force` is set — see the calibration timeout in _process().
        """
        if not self.samples:
            return False
        if len(self.samples) < CALIBRATION_MIN_FRAMES and not force:
            return False
        arr = np.array(self.samples)
        self.neutral_pitch = float(np.median(arr[:, 0]))
        self.neutral_roll  = float(np.median(arr[:, 1]))
        self.neutral_yaw   = float(np.median(arr[:, 2]))
        self.neutral_ty    = float(np.median(arr[:, 3]))
        self.neutral_tz    = float(np.median(arr[:, 4]))
        self.complete = True
        log.info(
            f"[HeadMotion] Calibration complete — "
            f"pitch={self.neutral_pitch:.1f}° roll={self.neutral_roll:.1f}° "
            f"yaw={self.neutral_yaw:.1f}°"
        )
        return True


# ---------------------------------------------------------------------------
# HeadMotionTracker — OpenXR backend
# ---------------------------------------------------------------------------

class HeadMotionTracker:
    """
    Polls the OpenXR HMD pose and exposes HeadMotionFrame via .latest.
    Falls back to zeros gracefully if OpenXR is unavailable.
    """

    def __init__(self, target_fps: float = 90.0):
        self._target_dt   = 1.0 / target_fps
        self._latest      = HeadMotionFrame.zero()
        self._lock        = threading.Lock()
        self._stop        = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._available   = False

        self._d_pitch = RollingDerivative()
        self._d_roll  = RollingDerivative()
        self._d_yaw   = RollingDerivative()
        self._d_ty    = RollingDerivative()

        self._calib:       CalibrationState = CalibrationState()
        self._calib_start: Optional[float]  = None

        # Set to True only once OpenVR hands us a pose that is actually valid.
        # `_available` alone means "openvr.init() succeeded", which happens as
        # soon as SteamVR is running — even with the headset asleep on a desk.
        self._openvr_connected = False
        self._last_valid_pose:  Optional[float] = None
        self._warned_no_pose = False

    @property
    def latest(self) -> HeadMotionFrame:
        with self._lock:
            return self._latest

    @property
    def is_available(self) -> bool:
        """
        True only while valid HMD poses are actually arriving.

        This used to return True the moment openvr.init() succeeded, so with
        SteamVR running but the headset idle the server believed head tracking
        was live, fed all-zero head features into the rule base, and reported
        "calibrating" forever because _process() was never reached.
        """
        if not self._openvr_connected or self._last_valid_pose is None:
            return False
        return (time.monotonic() - self._last_valid_pose) < POSE_TIMEOUT_SECONDS

    @property
    def calibrated(self) -> bool:
        return self._calib.complete

    @property
    def settling(self) -> bool:
        """True while poses are arriving but calibration is still accumulating."""
        return self.is_available and not self._calib.complete

    @property
    def waiting_for_pose(self) -> bool:
        """
        SteamVR is up but the HMD is not reporting a valid pose — usually the
        headset is asleep, off, or not being worn. Distinct from `settling`:
        no amount of waiting fixes it, so the UI must not show "calibrating".
        """
        return self._openvr_connected and not self.is_available

    @property
    def ready_in_ms(self) -> int:
        """Milliseconds until calibration is expected to lock; 0 when calibrated."""
        if not self.settling or self._calib_start is None:
            return 0
        elapsed = time.monotonic() - self._calib_start
        remaining = CALIBRATION_SECONDS - elapsed
        return max(0, int(remaining * 1000))

    @property
    def status_text(self) -> str:
        """Human-readable head tracking state for the TUI / get_calibration."""
        if not self._openvr_connected:
            return "unavailable"
        if self.waiting_for_pose:
            return "waiting for HMD pose"
        if self._calib.complete:
            return "calibrated"
        return "calibrating"

    def recalibrate(self):
        self._calib       = CalibrationState()
        self._calib_start = None
        for d in (self._d_pitch, self._d_roll, self._d_yaw, self._d_ty):
            d.reset()
        log.info("[HeadMotion] Recalibration requested.")

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="BrowSync-HeadMotion", daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    # -- Background thread ---------------------------------------------------

    def _run(self):
        try:
            import openvr
        except ImportError:
            log.warning(
                "[HeadMotion] openvr not installed — head motion disabled. "
                "Install with:  pip install openvr"
            )
            return

        # VRApplication_Background: skips the graphics-context requirement
        # that blocks SteamVR's OpenXR runtime in headless mode.
        try:
            vr = openvr.init(openvr.VRApplication_Background)
        except openvr.OpenVRError as e:
            log.warning(
                f"[HeadMotion] OpenVR init failed: {e}. "
                "Is SteamVR running? Head motion disabled."
            )
            return

        self._available = True
        self._openvr_connected = True
        log.info("[HeadMotion] OpenVR (background mode) connected. Starting HMD pose polling.")

        try:
            self._poll_loop(vr, openvr)
        finally:
            try:
                openvr.shutdown()
            except Exception:
                pass
            self._available = False
            self._openvr_connected = False
            self._last_valid_pose  = None
            log.info("[HeadMotion] OpenVR disconnected.")

    def _poll_loop(self, vr, openvr):
        hmd_idx = openvr.k_unTrackedDeviceIndex_Hmd

        while not self._stop.is_set():
            t_start = time.monotonic()

            try:
                poses = vr.getDeviceToAbsoluteTrackingPose(
                    openvr.TrackingUniverseStanding,
                    0.0,
                    openvr.k_unMaxTrackedDeviceCount,
                )
                hmd = poses[hmd_idx]

                if hmd.bDeviceIsConnected and hmd.bPoseIsValid:
                    m = hmd.mDeviceToAbsoluteTracking.m   # m[row][col]

                    qx, qy, qz, qw = _matrix34_to_quat(m)
                    pitch, roll, yaw = quat_to_euler_deg(qx, qy, qz, qw)
                    ty = float(m[1][3])   # Y position (up)
                    tz = float(m[2][3])   # Z position (backward, same sign as OpenXR)

                    if self._last_valid_pose is None:
                        log.info("[HeadMotion] First valid HMD pose received.")
                    self._last_valid_pose = t_start
                    self._warned_no_pose  = False

                    frame = self._process(pitch, roll, yaw, ty, tz, t_start)
                    with self._lock:
                        self._latest = frame
                else:
                    # Say so once, rather than silently reporting head tracking
                    # as available while feeding zeros into the rule base.
                    if not self._warned_no_pose:
                        self._warned_no_pose = True
                        log.warning(
                            "[HeadMotion] SteamVR is running but the HMD is not "
                            "reporting a valid pose (headset asleep / off / not "
                            "worn). Head tracking is inactive until it does."
                        )
                    with self._lock:
                        self._latest = HeadMotionFrame.zero()

            except Exception as e:
                log.debug(f"[HeadMotion] Poll error: {e}")
                with self._lock:
                    self._latest = HeadMotionFrame.zero()

            elapsed = time.monotonic() - t_start
            sleep   = self._target_dt - elapsed
            if sleep > 0:
                time.sleep(sleep)

    def _process(self, pitch, roll, yaw, ty, tz, t) -> HeadMotionFrame:
        # Calibration phase
        if not self._calib.complete:
            if self._calib_start is None:
                self._calib_start = t
                log.info("[HeadMotion] Calibrating — hold head in neutral position...")
            self._calib.add(pitch, roll, yaw, ty, tz)

            elapsed = t - self._calib_start
            if elapsed >= CALIBRATION_SECONDS:
                # finalise() refuses below CALIBRATION_MIN_FRAMES samples and
                # returns False, leaving `complete` unset — so a low pose rate
                # left this retrying every frame with no way out and the UI
                # pinned on "calibrating". After the timeout, lock in with what
                # we have; a slightly noisier neutral beats never calibrating.
                if not self._calib.finalise() and elapsed >= CALIBRATION_TIMEOUT_SECONDS:
                    log.warning(
                        f"[HeadMotion] Only {len(self._calib.samples)} pose samples "
                        f"in {elapsed:.1f}s (wanted {CALIBRATION_MIN_FRAMES}). "
                        "Locking calibration in anyway — head tracking may be noisy."
                    )
                    self._calib.finalise(force=True)
            # During settling: emit raw normalized frame (neutral = 0, no velocity history)
            return HeadMotionFrame(
                pitch=normalise(pitch, PITCH_RANGE_DEG),
                roll=normalise(roll,   ROLL_RANGE_DEG),
                yaw=normalise(yaw,     YAW_RANGE_DEG),
                head_y=normalise(ty,   TRANS_Y_RANGE_M),
                head_z=normalise(tz,   TRANS_Z_RANGE_M),
            )

        # Offsets from neutral
        dp = pitch - self._calib.neutral_pitch
        dr = roll  - self._calib.neutral_roll
        dy = yaw   - self._calib.neutral_yaw
        dty = ty   - self._calib.neutral_ty
        dtz = tz   - self._calib.neutral_tz

        pv, pa = self._d_pitch.push(dp,  t)
        rv, _  = self._d_roll.push(dr,   t)
        yv, _  = self._d_yaw.push(dy,    t)
        tv, ta = self._d_ty.push(dty,    t)

        return HeadMotionFrame(
            pitch        = normalise(dp,  PITCH_RANGE_DEG),
            roll         = normalise(dr,  ROLL_RANGE_DEG),
            yaw          = normalise(dy,  YAW_RANGE_DEG),
            head_y       = normalise(dty, TRANS_Y_RANGE_M),
            head_z       = normalise(dtz, TRANS_Z_RANGE_M),
            pitch_vel    = normalise(pv,  ROT_VEL_RANGE),
            roll_vel     = normalise(rv,  ROT_VEL_RANGE),
            yaw_vel      = normalise(yv,  ROT_VEL_RANGE),
            head_y_vel   = normalise(tv,  TRANS_VEL_RANGE),
            pitch_accel  = normalise(pa,  ROT_ACCEL_RANGE),
            head_y_accel = normalise(ta,  TRANS_ACCEL_RANGE),
        )