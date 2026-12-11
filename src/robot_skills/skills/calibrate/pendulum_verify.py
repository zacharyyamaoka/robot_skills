"""Check a calibrated pendulum joint in use: hold a few angles and track the moves between them with PD + gravity feed-forward
taken from its records, judged from the joint encoder.

    verify = VerifyPendulum()
    sequence = verify(joint, zero_offset_rad=z, gravity_nm=g, period_s=dt, start_rad=q)   # pure: a JointCommandSequence
    run = run_sequence(hw, sequence)
    verdict = verify.judge(run, joint, zero_offset_rad=z)                                  # pure: VerifyVerdict

WHY a check after calibrating (Milestone 2, 2026-12-10: "Verify (hold + short track with PD + gravity FF from the record)"):
a fitted value can be right on paper and wrong in use (a sign, a gravity load that cannot hold the link). The values are used
exactly as a controller would use them, and the encoder says whether the joint went where it was told and stayed there.

WHY these gains (1500 N.m/rad, 30 N.m.s/rad), no integrator: commissioning_agent PEP 0001 section 5. At rest a PD loop with no
integrator stops wherever friction lets it, up to static friction / stiffness from the target; static friction here is up to
0.84 N.m, so 0.1 deg needs more than 480 N.m/rad. Zach, 2026-11-13: PD + feed-forward only, ki = 0.

What it cannot see: the zero. The encoder and the commands share the board's frame, so a zero that is off moves the target
and the reading together. The homing gate is what holds the zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

DEG = math.pi / 180.0
APPROACH = "verify approach"
MOVE = "verify move"
HOLD = "verify hold"


@dataclass(frozen=True)
class VerifyVerdict:
    """What the check found: `passed`, the worst hold error and tracking error in degrees (a person reads them), and why."""

    passed: bool
    hold_worst_deg: float
    track_worst_deg: float
    settled: bool
    reason: str


@dataclass(frozen=True)
class VerifyPendulum:
    """Settings (degrees and seconds where a person reads them).

    - `targets_deg`: the joint angles held in turn (joint angle 0 = hanging straight down). WHY within +-15 deg: gravity up to
      5.6 N.m x sin 15 deg plus friction stays under the 3 N.m cap.
    - `move_s`: each move between targets (minimum jerk). The first move, from wherever the joint rests, is an approach at
      `approach_rad_s` and is not judged for tracking.
    - `dwell_s`: the rest at each target; the hold is judged over its last `hold_window_s`.
    - `hold_gate_deg`, `track_gate_deg`, `settled_rad_s`: the verdict's limits. WHY 0.1 and 0.25 deg: the ruler's gates
      (PEP 0001 section 3); a hold within 0.1 deg at rest, a move within 0.25 deg of its plan.
    - `stiffness_nm_rad`, `damping_nm_s_rad`, `max_effort_nm`: the board's PD and the cap.
    - `settle_measure`: how "at rest" is judged over the hold window. "speed" (the default): every reading's speed at most
      `settled_rad_s`. "position": the window's position spread over its length at most `settled_rad_s`. WHY "position" for
      a real board (CAN 11, the homing's WHY): its per-tick speed is noise of sigma 0.33 deg/s, so a joint dead still on its
      encoder (2 counts peak to peak) reads "moving" on its worst speed sample.
    - `friction_band_rad_s`: the speed over which the Coulomb feed-forward (`coulomb_nm` in the call) blends in:
      Fc tanh(plan speed / band). WHY on the PLAN's speed and zero at rest (Milestone 2 wave 3, the real CAN 11 joint): a
      move that cancels friction arrives on its target, and friction then holds it there with no torque needed; a term on the
      measured speed would close a loop through the bus delay."""

    targets_deg: tuple[float, ...] = (-10.0, 10.0, 0.0)
    move_s: float = 1.5
    dwell_s: float = 1.2
    hold_window_s: float = 0.3
    approach_rad_s: float = 0.5
    hold_gate_deg: float = 0.1
    track_gate_deg: float = 0.25
    settled_rad_s: float = 0.01
    stiffness_nm_rad: float = 1500.0
    damping_nm_s_rad: float = 30.0
    max_effort_nm: float = 3.0
    follow_tolerance_deg: float = 1.0
    settle_measure: str = "speed"
    friction_band_rad_s: float = 0.002

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets_deg", tuple(float(v) for v in self.targets_deg))
        if not self.targets_deg:
            raise ValueError("VerifyPendulum needs at least one target")
        if any(abs(v) > 15.0 for v in self.targets_deg):
            raise ValueError(f"VerifyPendulum targets must be within +-15 deg (the cap holds gravity there), got {self.targets_deg}")
        for name in ("move_s", "dwell_s", "hold_window_s", "approach_rad_s", "hold_gate_deg", "track_gate_deg", "stiffness_nm_rad",
                     "max_effort_nm", "follow_tolerance_deg"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"VerifyPendulum.{name} must be finite and positive, got {value!r}")
        if self.settle_measure not in ("speed", "position"):
            raise ValueError(f"VerifyPendulum.settle_measure must be 'speed' or 'position', got {self.settle_measure!r}")
        if self.hold_window_s > self.dwell_s:
            raise ValueError("VerifyPendulum.hold_window_s must fit in dwell_s")

    # ------------------------------------------------------------------ the plan (pure)

    def _tape(self, joint: str, a: float, b: float, move_s: float, period_s: float, frame: dict) -> Any:
        """A minimum-jerk move from joint angle a to b over move_s, then dwell_s still at b, as a board-frame command tape with
        the gravity feed-forward of every row."""
        import numpy as np  # noqa: PLC0415
        from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: PLC0415

        t = np.arange(0.0, move_s + self.dwell_s + period_s / 2.0, period_s)
        s = np.clip(t / move_s, 0.0, 1.0)
        angle = a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        speed = np.where(t <= move_s, (b - a) * (30 * s**2 - 60 * s**3 + 30 * s**4) / move_s, 0.0)
        zero, sign, gravity = frame["zero_offset_rad"], frame["joint_sign"], frame["gravity_nm"]
        ff = gravity * np.sin(angle) + frame.get("coulomb_nm", 0.0) * np.tanh(speed / self.friction_band_rad_s)
        ff = np.clip(ff, -self.max_effort_nm, self.max_effort_nm)
        n = len(t)
        return ServoCommandTrajectory(
            t=t, joint_names=(joint,), positions=((angle - zero) / sign).reshape(-1, 1), velocities=(speed / sign).reshape(-1, 1),
            feedforward_effort=(ff / sign).reshape(-1, 1), stiffness=np.full((n, 1), self.stiffness_nm_rad),
            damping=np.full((n, 1), self.damping_nm_s_rad), max_effort=np.full((n, 1), self.max_effort_nm))

    def __call__(self, joint: str, *, zero_offset_rad: float, gravity_nm: float, period_s: float, joint_sign: float = 1.0,
                 start_rad: float = 0.0, coulomb_nm: float = 0.0) -> Any:
        """The check as one JointCommandSequence: approach the first target from `start_rad`, then move to each next one.
        `gravity_nm` is the gravity torque at horizontal (gravity_moment x g) from the calibration record; `coulomb_nm` the
        Coulomb friction fed forward on the plan's speed (0: none, the landed check)."""
        from robot_msgs.control import JointCommandSequence  # noqa: PLC0415
        from robot_msgs.control.helpers import follow  # noqa: PLC0415

        frame = {"zero_offset_rad": float(zero_offset_rad), "joint_sign": float(joint_sign), "gravity_nm": float(gravity_nm),
                 "coulomb_nm": float(coulomb_nm)}
        tolerance = self.follow_tolerance_deg * DEG
        steps: list = []
        here = float(start_rad)
        for k, target_deg in enumerate(self.targets_deg):
            target = target_deg * DEG
            move_s = self.move_s if k else max(self.move_s, abs(target - here) / self.approach_rad_s)
            tape = self._tape(joint, here, target, move_s, period_s, frame)
            steps += follow(tape, self.max_effort_nm, tolerance=tolerance, timeout=float(tape.t[-1]) + 3.0,
                            name=f"{MOVE if k else APPROACH} {k}")
            here = target
        return JointCommandSequence(name=f"verify {joint}: hold and track with the recorded gravity", joint_names=(joint,),
                                    steps=tuple(steps))

    # ------------------------------------------------------------------ the verdict (pure)

    def plan_at(self, k: int, t_into: float, start_rad: float) -> float | None:
        """Where the plan has joint angle at `t_into` seconds into step k (None past the plan)."""
        target = self.targets_deg[k] * DEG
        a = start_rad if k == 0 else self.targets_deg[k - 1] * DEG
        move_s = self.move_s if k else max(self.move_s, abs(target - a) / self.approach_rad_s)
        s = min(1.0, max(0.0, t_into / move_s))
        return a + (target - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)

    def judge(self, run: Any, joint: str, *, zero_offset_rad: float, joint_sign: float = 1.0, start_rad: float = 0.0) -> VerifyVerdict:
        """Hold and tracking errors from the encoder, against the plan."""
        if run is None or not getattr(run, "states", None):
            return VerifyVerdict(False, math.nan, math.nan, False, "the check never ran")
        if getattr(run, "status", "done") != "done":
            reason = getattr(getattr(run, "result", None), "reason", "") or run.status
            return VerifyVerdict(False, math.nan, math.nan, False, f"the check ended {run.status}: {reason}")
        order = tuple(run.states[0].name)
        j = order.index(joint)
        stamps = [float(s.header.stamp) for s in run.states]
        angle = [joint_sign * float(s.position[j]) + zero_offset_rad for s in run.states]
        speed = [abs(float(s.velocity[j])) if s.velocity is not None else math.nan for s in run.states]
        begins = {}
        for start, name in run.steps:
            begins.setdefault(str(name), float(start))
        ends = sorted(begins.values()) + [stamps[-1]]
        hold_worst, track_worst, settled = 0.0, 0.0, True
        for k, target_deg in enumerate(self.targets_deg):
            name = f"{MOVE if k else APPROACH} {k}"
            if name not in begins:
                return VerifyVerdict(False, math.nan, math.nan, False, f"the check never reached {name!r}")
            begin = begins[name]
            end = min(e for e in ends if e > begin)
            target = target_deg * DEG
            a = start_rad if k == 0 else self.targets_deg[k - 1] * DEG
            move_s = self.move_s if k else max(self.move_s, abs(target - a) / self.approach_rad_s)
            window = [i for i, t in enumerate(stamps) if end - self.hold_window_s <= t <= end]
            if not window:
                return VerifyVerdict(False, math.nan, math.nan, False, f"{name}: no reading in its hold window")
            hold_worst = max(hold_worst, max(abs(angle[i] - target) for i in window))
            if self.settle_measure == "position":
                spread = max(angle[i] for i in window) - min(angle[i] for i in window)
                settled = settled and spread <= self.settled_rad_s * self.hold_window_s
            else:
                settled = settled and max(speed[i] for i in window) <= self.settled_rad_s
            if k:
                for i, t in enumerate(stamps):
                    if begin <= t <= begin + move_s:
                        # WHY no extra period: run_sequence stamps a step with the state read after its first write, so
                        # the reading at t answers the tape row at t - begin (measured on the CAN 11 twin, 2026-12-10: one
                        # period ahead read 0.34 deg on a joint that tracked within 0.09 deg)
                        due = self.plan_at(k, t - begin, start_rad)
                        track_worst = max(track_worst, abs(angle[i] - due))
        hold_deg, track_deg = math.degrees(hold_worst), math.degrees(track_worst)
        passed = hold_deg <= self.hold_gate_deg and track_deg <= self.track_gate_deg and settled
        words = (f"worst hold {hold_deg:.3f} deg (gate {self.hold_gate_deg:g}), worst tracking {track_deg:.3f} deg "
                 f"(gate {self.track_gate_deg:g}), {'at rest' if settled else 'NOT at rest'}")
        return VerifyVerdict(passed, hold_deg, track_deg, settled, words)


__all__ = ["VerifyPendulum", "VerifyVerdict"]
