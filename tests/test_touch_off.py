"""Guarded touch-off (skills/calibrate/touch_off.py): a pure spec run by one controller recovers a HIDDEN surface height.

Two plants, the controller told neither's truth:
- a quasi-static PD slide (device-free, milliseconds): a drive that only moves once its command leads it by the friction's
  worth, a spring belt at a hidden height, noisy torque. Proves the law: tare after breakaway, the per-drive trip, the
  press-ramp intercept, Klipper-style repeats, the push bound, and that the always-armed safety trip stops a crash
  without ever being read as the contact.
- the sim2real full-arm contact twin of bam_fb_v2 (MuJoCo, the stock belt; skipped without its stack): one touch with
  two samples on a hidden belt with the measured J2 / C1 torque noise and the fitted JMC cogging on J2 / C1. Bed Level's tools/fivebar_touch_sim.py sweeps it.

Run the twin test with the full-arm stack (tests/twins.py's recipe), e.g.
    env BAM_LANE_NO_DEVICES=1 PYTHONPATH=src:tests:../robot_msgs/src:../robot_models/src:../sim2real/src:../robot_controllers/src:\
../../dev/bam_cad_descriptions:../bam_robot_descriptions/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -c \
'import site,sys,pytest; site.addsitedir("/home/bam/sim2real/.venv/lib/python3.14/site-packages"); sys.exit(pytest.main(sys.argv[1:]))' \
-q -s tests/test_touch_off.py
"""

from __future__ import annotations

import json
import math
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from purity import names_in

NAMES = ("x_slide", "y_slide", "z_slide")
G_N = 9.0          # the slide's weight the nominal model knows
FRICTION_N = 2.0   # Coulomb, hidden from the controller
KP_N_M = 400.0     # the PD's stiffness: a soft servo (2 N of friction = 5 mm of lag)


def _spec(**overrides):
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, Touch, TouchOffSpec

    base = dict(
        touches=(Touch("t000", (0.2, 0.0, 0.010)),),
        stop_residual_nm={"z_slide": 0.6},
        safety=SafetyTrip(load_nm={"z_slide": 6.0}, short_nm={"z_slide": 15.0}),
        speed_m_s=0.002, samples=3, max_travel_m=0.02, max_lead_m=0.012,
        breakaway_lead_m=0.007,     # the slide's friction takes 5 mm of lead: the breakaway bound must exceed it
        leg_residual_nm=3.0,        # ... and 2 N of drive effort: the legs' bound must exceed it
    )
    base.update(overrides)
    return TouchOffSpec(**base)


def _copy():
    return SimpleNamespace(
        tool_position=lambda q: np.array([q[n] for n in NAMES]),
        inverse_kinematics=lambda point, seed=None: dict(zip(NAMES, point, strict=True)),
        gravity_effort=lambda q: {"x_slide": 0.0, "y_slide": 0.0, "z_slide": G_N},
    )


class _Slide:
    """Quasi-static z slide on a PD + FF drive: it stays put until |kp (cmd - z)| exceeds the friction, then follows with
    that lag; on the belt (stiffness k, hidden height) the spring takes the push. Torque readings carry noise."""

    def __init__(self, belt_m, k_n_m=2.0e5, noise_n=0.08, seed=0, crash_at_s=None, ripple_n=0.0, ripple_period_m=0.004):
        self.belt, self.k, self.noise = belt_m, k_n_m, noise_n
        self.z, self.cmd, self.ff = 0.012, 0.012, G_N
        self.rng = np.random.default_rng(seed)
        self.crash_at_s = crash_at_s
        self.ripple_n, self.ripple_period_m = ripple_n, ripple_period_m
        self.peak_n, self.first_contact_s = 0.0, None

    def step(self, t, cmd_z, ff):
        self.cmd, self.ff = cmd_z, ff
        push = KP_N_M * (cmd_z - self.z)
        if abs(push) > FRICTION_N:                      # breaks away: moves until only the friction is left
            self.z = cmd_z - math.copysign(FRICTION_N, push) / KP_N_M
        if self.z < self.belt:                          # on the belt: the spring and the PD share the push
            self.z = (KP_N_M * cmd_z + self.k * self.belt + FRICTION_N) / (KP_N_M + self.k)
            self.first_contact_s = self.first_contact_s if self.first_contact_s is not None else t
        self.peak_n = max(self.peak_n, self.k * max(0.0, self.belt - self.z))

    def effort(self, t):
        crash = 40.0 if self.crash_at_s is not None and t >= self.crash_at_s else 0.0
        # a cogging-like ripple locked to position: the PD answers it, so the measured torque carries it
        ripple = self.ripple_n * math.sin(2 * math.pi * self.z / self.ripple_period_m)
        return self.ff + KP_N_M * (self.cmd - self.z) + crash + ripple + self.noise * self.rng.standard_normal()


def _run(spec, plant, max_s=120.0, dt=0.02, gap_at_s=None, gap_s=0.0):
    from robot_skills.skills.calibrate.touch_off import TouchOffController

    c = TouchOffController(_copy(), spec, NAMES)
    t, effort = 0.0, plant.effort(0.0)
    while not c.done and t < max_s:
        cmd = c.step(t, {"x_slide": 0.2, "y_slide": 0.0, "z_slide": plant.z}, {"x_slide": 0.0, "y_slide": 0.0, "z_slide": effort})
        if cmd is None:
            break
        effort = plant.effort(t)       # WHY read before the step: a reply carries the torque of the PREVIOUS command
        t += dt
        if gap_at_s is not None and gap_at_s <= t < gap_at_s + dt:
            t += gap_s                 # an exchange stall: the next reply comes gap_s late
        plant.step(t, cmd.position["z_slide"], cmd.feedforward["z_slide"])
    return c


def test_touch_off_is_pure_and_its_spec_round_trips():
    from robot_skills.skills.calibrate import touch_off
    from robot_skills.skills.calibrate.touch_off import TouchOffSpec

    assert names_in(Path(touch_off.__file__).read_text(encoding="utf-8")) == ([], [])
    spec = _spec()
    again = TouchOffSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again == spec and again.to_dict()["schema"] == "bam-touch-off-spec/1"


def test_a_watched_drive_without_a_safety_level_is_refused():
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, TouchOffController

    with pytest.raises(ValueError, match="safety trip must be armed"):
        TouchOffController(_copy(), _spec(safety=SafetyTrip(load_nm={}, short_nm={})), NAMES)


@pytest.mark.parametrize("belt_mm", (-1.7, 0.4, 2.9))
def test_repeated_touches_recover_a_hidden_belt_height(belt_mm):
    plant = _Slide(belt_mm / 1000, seed=int(belt_mm * 10) % 7)
    c = _run(_spec(), plant)
    call = c.calls[0]
    assert c.safety_tripped is None
    assert call["samples"] == 3
    contact_z = 0.010 - call["contact_s_m"]
    error_mm = (contact_z - plant.belt) * 1000
    print(f"hidden belt {belt_mm:+.2f} mm: contact {contact_z * 1000:+.4f} mm, error {error_mm:+.4f} mm, "
          f"spread {call['spread_m'] * 1000:.4f} mm, peak {plant.peak_n:.2f} N")
    assert abs(error_mm) < 0.05
    assert call["spread_m"] < 0.0003
    # the push bound: the trip comes long before the PD could press with its full lead
    assert plant.peak_n < KP_N_M * 0.012
    for trace in call["out"]["traces"]:
        assert trace["stopped_by"] == "force"
        assert trace["contact_index"] is not None and trace["contact_sigma_m"] > 0


def test_a_miss_stops_on_the_travel_guard_and_reports_no_contact():
    plant = _Slide(-0.050)
    c = _run(_spec(samples=1), plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "travel" and call["contact_s_m"] is None


def test_the_safety_trip_stops_a_crash_and_is_never_the_contact():
    plant = _Slide(-0.050, crash_at_s=3.0)
    c = _run(_spec(samples=1), plant)
    assert c.safety_tripped is not None and "z_slide" in c.safety_tripped["reason"]
    assert c.done and c.calls and c.calls[0]["contact_s_m"] is None
    assert any(e["kind"] == "safety_trip" for e in c.events)


twin = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("mujoco", "sim2real", "robot_controllers", "bam_cad_descriptions")),
    reason="the full-arm contact twin's stack is not importable here (tests/twins.py)",
)


@twin
def test_fivebar_twin_touch_recovers_a_hidden_belt():
    """bam_fb_v2 on the stock contact twin: a hidden belt 1.2 mm off nominal and softer than the stock stiff belt, the
    rig's measured J2 / C1 torque noise and the JMC cogging, the runner's J2 / C1 gains (kp x2.5, kd x4), a 50 Hz exchange
    with the boards' one-exchange torque lag, starting 20 mm above the nominal plane."""
    from robot_msgs.control import ServoCommand  # noqa: F401  (the run's command type; imported for a clear skip)
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, Touch, TouchOffSpec, run_touch_off
    from sim2real.hardware import FullArmContactWorld
    from sim2real.sim.homing import fullarm_plant as stock
    from test_belt_plane import _FullArmProbe
    from twins import open_twin

    belt, xy = 0.0832, (0.205, 0.01)
    rd = _FullArmProbe()
    names = rd.joint_names
    start = (xy[0], xy[1], 0.082 + 0.020)          # 20 mm above the nominal plane (the owner's review)
    q0 = np.array([rd.inverse_kinematics(start)[n] for n in names])
    rd.home = tuple(q0)
    rd._orientation = rd._point_and_orientation(q0)[1]
    j1, j2, c1, w1, w2, w3, claw = np.degrees(q0)
    arm = stock.ArmStart("touch start", j2 + 90.0, c1 + 137.45861811322, (w1, w2, w3), claw, knee=-1, j1_deg=j1)
    world = FullArmContactWorld(start=arm, belt_top_m=belt, start_held=True, settle_s=0.0, cogging=True,
                                encoder_offset=dict.fromkeys(names, 0.0))
    watch = ("revolute_6", "revolute_7")
    load = {"revolute_3": 3.139, "revolute_6": 1.598, "revolute_7": 1.619}       # fullarm_jtc LOAD_NM_SLOW, CAN 11-13
    short = {"revolute_3": 7.263, "revolute_6": 1.954, "revolute_7": 1.798}      # fullarm_jtc SHORT_LOAD_NM
    # the runner's gains: kp x2.5 (tview_run MOVE_KP_SCALE) on the boards' record kp 144 / 200 N.m/rev, kd x4; its vertical
    # stiffness with the tool held sideways, pinv(J)^T Kq pinv(J) zz, ~0.9 N/mm here
    kp = {"revolute_6": 144.0 * 2.5, "revolute_7": 200.0 * 2.5}
    base = np.asarray(rd.tool_position(dict(zip(names, q0))), float)
    J = np.zeros((3, 2))
    for c, j in enumerate(watch):
        moved = dict(zip(names, q0))
        moved[j] += 1e-6
        J[:, c] = (np.asarray(rd.tool_position(moved), float) - base) / 1e-6
    Jp = np.linalg.pinv(J)
    stiffness = float((Jp.T @ np.diag([kp[j] / (2 * math.pi) for j in watch]) @ Jp)[2, 2])
    spec = TouchOffSpec(touches=(Touch("t000", start),), stop_residual_nm=dict.fromkeys(watch, 0.35),
                        ungated_stop_nm={"revolute_6": 1.0, "revolute_7": 0.55},
                        safety=SafetyTrip(load_nm=load, short_nm=short), speed_m_s=0.002, samples=2, max_travel_m=0.028,
                        servo_stiffness_n_m=stiffness)
    rng = np.random.default_rng(3)
    index = {j: names.index(j) for j in names}
    previous = {}

    def bus(effort):
        effort = np.array(effort, float)
        lagged = previous.get("e")
        previous["e"] = effort.copy()
        if lagged is not None:
            for j in ("revolute_3", "revolute_6", "revolute_7"):
                effort[index[j]] = lagged[index[j]]
        effort[index["revolute_6"]] += 0.10 * rng.standard_normal()
        effort[index["revolute_7"]] += 0.09 * rng.standard_normal()
        return np.round(effort / 0.01) * 0.01

    class FiftyHz:
        def __init__(self, hw):
            self.hw, self.joint_names = hw, hw.joint_names

        def read(self):
            return self.hw.read()

        def write(self, command):
            self.hw.write(command)
            self.hw.read()
            self.hw.write(command)

    from dataclasses import replace
    with open_twin("fullarm_contact", world) as hw:
        model = hw.backend.plant.rig.model
        model.geom_solref[model.geom(stock.BELT).id] = (0.006, 1.0)
        for role in ("J2", "C1"):
            state = hw.backend.plant.sim.states[role]
            cfg = state.drive.config
            state.drive = replace(state.drive, config=replace(cfg, kp=cfg.kp * 2.5, kd=cfg.kd * 4.0))
        contact_seen = []
        c = run_touch_off(FiftyHz(hw), rd, spec, effort_filter=bus, max_s=150.0,
                          on_tick=lambda t, s, ctl: contact_seen.append(f"{stock.BELT}/hard_stop_3" in hw.backend.plant.belt_contacts()))
    assert c.calls, [(round(e["t_s"], 2), e["kind"]) for e in c.events]
    call = c.calls[0]
    assert c.safety_tripped is None, c.safety_tripped
    assert call["samples"] == 2, [e for e in c.events if e["kind"] in ("no_contact", "trip")]
    error_mm = (start[2] - call["contact_s_m"] - belt) * 1000
    print(f"bam_fb_v2 twin: hidden belt {belt * 1000:.2f} mm, contact error {error_mm:+.4f} mm, "
          f"spread {call['spread_m'] * 1000:.4f} mm")
    assert abs(error_mm) < 0.1
    assert any(contact_seen), "the touch must have physically touched the belt"


def test_a_position_ripple_over_the_trip_line_does_not_trip_a_stall_gated_touch():
    """The owner's review: J2 cogging +-0.45 N.m against a 0.35 trip. Here a +-0.45 ripple with a 4 mm period at the tool
    (the real JMC period there is ~55 mm: this is the adversarial case) against a 0.6 trip. Residual alone trips in free
    air (the mutation); gated by the stall, the touch reads the hidden belt."""
    belt = -0.0021
    gated = _run(_spec(samples=1), _Slide(belt, ripple_n=0.45, seed=4))
    call = gated.calls[0]
    assert call["out"]["stopped_by"] == "force" and abs(0.010 - call["contact_s_m"] - belt) < 5e-5
    # the mutation: no stall gate, a ripple the running tare cannot follow (+-0.9 over 4 mm)
    plant = _Slide(belt, ripple_n=0.9, seed=4)
    ungated = _run(_spec(samples=1, stall_fraction=None), plant)
    trace = ungated.calls[0]["out"]["traces"][0]
    trip_t = trace["t_s"][trace["trip_index"]]
    assert plant.first_contact_s is None or trip_t < plant.first_contact_s, "without the stall gate the ripple must trip first"


def test_an_exchange_lapse_neither_jumps_the_command_nor_trips():
    spec = _spec(samples=1)
    plant = _Slide(-0.0015)
    c = _run(spec, plant, gap_at_s=2.0, gap_s=0.4)
    lapses = [e for e in c.events if e["kind"] == "lapse"]
    assert lapses and lapses[0]["gap_s"] > 0.4
    trace = c.calls[0]["out"]["traces"][0]
    jumps = np.diff(np.asarray(trace["s_cmd_m"]))
    assert jumps.max() <= max(spec.speed_m_s, spec.approach_speed_m_s) * spec.max_step_s + 1e-12
    assert abs(0.010 - c.calls[0]["contact_s_m"] - plant.belt) < 5e-5


def test_a_capture_hold_keeps_the_tool_on_the_contact_for_the_camera():
    c = _run(_spec(samples=2, capture_hold_s=1.5), _Slide(0.0008))
    captures = [e for e in c.events if e["kind"] == "capture"]
    assert len(captures) == 2
    for trace in c.calls[0]["out"]["traces"]:
        held = np.asarray(trace["t_s"])[trace["trip_index"]:]
        assert held[-1] - held[0] >= 1.5 + 0.2 - 0.021



# ---- the five-bar owner's review of 410ce00 (2026-12-01): each a failing-first test, from the reviewer's repros ----

def _run_rows(spec, plant, max_s=120.0, dt=0.02):
    """_run, also returning (t, phase, cmd z, tool z, belt force) per exchange."""
    from robot_skills.skills.calibrate.touch_off import TouchOffController

    c = TouchOffController(_copy(), spec, NAMES)
    t, effort, rows = 0.0, plant.effort(0.0), []
    while not c.done and t < max_s:
        cmd = c.step(t, {"x_slide": 0.2, "y_slide": 0.0, "z_slide": plant.z}, {"x_slide": 0.0, "y_slide": 0.0, "z_slide": effort})
        if cmd is None:
            break
        effort = plant.effort(t)
        t += dt
        plant.step(t, cmd.position["z_slide"], cmd.feedforward["z_slide"])
        rows.append((t, cmd.phase, cmd.position["z_slide"], plant.z, plant.k * max(0.0, plant.belt - plant.z), cmd.follow))
        if cmd.follow:
            break
    return c, rows


@pytest.mark.parametrize("samples", (1, 3))
def test_the_lift_starts_from_the_measured_tool_and_never_presses_again(samples):
    """Review 1 (lift_bug.py): the final lift started from the last COMMANDED point, 6.4 mm below the tool."""
    c, rows = _run_rows(_spec(samples=samples), _Slide(0.0004, seed=1))
    lift = [r for r in rows if r[1] == "lift"]
    assert lift, "the touch must lift"
    assert lift[0][2] >= lift[0][3] - 1e-4, f"first lift command {lift[0][2]*1e3:.2f} mm under the tool {lift[0][3]*1e3:.2f} mm"
    assert max(r[4] for r in lift) < 0.05, "the lift must not press the belt"


@pytest.mark.parametrize("ratio", (1.5, 1.0, 0.5))
def test_a_surface_softer_than_the_servo_trips_on_the_ungated_line(ratio):
    """Review 2 (soft_belt.py): belt stiffness <= 1.5x the servo's never stalls the tool; the stall-gated line alone timed
    out after 20 s holding 1.4-2.5 N. The ungated line above the ripple trips it, and the press ramp reports the belt's
    stiffness."""
    k = ratio * KP_N_M
    spec = _spec(samples=1, speed_m_s=0.001, max_travel_m=0.02, ungated_stop_nm={"z_slide": 1.0}, sample_timeout_s=60.0)
    plant = _Slide(0.0, k_n_m=k, seed=1)
    c, _ = _run_rows(spec, plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "force", call["out"]["stopped_by"]
    assert call["contact_stiffness_n_m"] is not None and call["contact_stiffness_n_m"] < 3 * k
    # a belt this soft (0.2-0.6 N/mm) blurs the intercept: the review's ask is that it trips at all and says how soft
    assert abs(0.010 - call["contact_s_m"]) < 0.0015, f"soft belt contact {0.010 - call['contact_s_m']:.5f} m"


def test_force_bounds_are_newtons_over_the_servo_stiffness():
    """Review 3: the lead bounds are set in newtons; with the servo's stiffness given, push_force_n / k etc."""
    spec = _spec(servo_stiffness_n_m=930.0, push_force_n=2.5, max_force_n=6.0, breakaway_force_n=3.0)
    assert spec.lead("push") == pytest.approx(2.5 / 930.0)
    assert spec.lead("max") == pytest.approx(6.0 / 930.0)
    assert spec.lead("breakaway") == pytest.approx(3.0 / 930.0)


def test_a_tool_blocked_at_the_start_is_pushed_no_harder_than_the_breakaway_bound():
    """Review 4: before the tare the lead was 20 mm at 20 mm/s (~18.6 N blocked at the start). Now the breakaway bound."""
    spec = _spec(samples=1, servo_stiffness_n_m=KP_N_M, breakaway_force_n=3.0, max_force_n=3.0, sample_timeout_s=5.0)
    plant = _Slide(0.0100, seed=2)          # the belt right at the start: blocked from the first millimetre
    c, rows = _run_rows(spec, plant)
    assert plant.peak_n <= 3.0 + FRICTION_N + 0.2, f"peak {plant.peak_n:.2f} N"


def test_a_safety_trip_holds_the_measured_pose_and_asks_to_follow():
    """Review 5: the safety trip kept the last command; it must hold where the arm IS and enter the follower."""
    plant = _Slide(-0.050, crash_at_s=3.0)
    c, rows = _run_rows(_spec(samples=1), plant)
    last = rows[-1]
    assert last[1] == "safety" and last[5] is True
    assert abs(last[2] - c.safety_tripped["positions"]["z_slide"]) < 1e-12


def test_a_tick_runs_no_inverse_kinematics():
    """Review 6: scipy IK in step() took 9.8 ms median, 77 ms max, against a 10 ms tick. Paths are tabled up front."""
    from robot_skills.skills.calibrate.touch_off import TouchOffController

    copy = _copy()
    calls = {"n": 0}
    ik = copy.inverse_kinematics

    def counted(point, seed=None):
        calls["n"] += 1
        return ik(point, seed=seed)

    copy.inverse_kinematics = counted
    c = TouchOffController(copy, _spec(samples=1), NAMES)
    built = calls["n"]
    assert built > 0
    plant = _Slide(0.0004)
    t, effort = 0.0, plant.effort(0.0)
    while not c.done and t < 60:
        cmd = c.step(t, {"x_slide": 0.2, "y_slide": 0.0, "z_slide": plant.z}, {"x_slide": 0.0, "y_slide": 0.0, "z_slide": effort})
        if cmd is None:
            break
        effort = plant.effort(t)
        t += 0.02
        plant.step(t, cmd.position["z_slide"], cmd.feedforward["z_slide"])
    assert c.calls and calls["n"] == built, f"{calls['n'] - built} IK calls inside ticks"


def test_a_belt_touch_must_move_against_the_frames_up():
    """Review 8: the rig's belt frame is y-down; (0, 0, -1) there would move along the belt."""
    from robot_skills.skills.calibrate.touch_off import Touch, TouchOffController

    with pytest.raises(ValueError, match="against up_axis"):
        TouchOffController(_copy(), _spec(up_axis=(0.0, -1.0, 0.0)), NAMES)
    TouchOffController(_copy(), _spec(up_axis=(0.0, -1.0, 0.0), touches=(Touch("t", (0.2, 0.010, 0.0), (0.0, 1.0, 0.0)),)), NAMES)



def test_a_touch_that_cannot_read_lifts_after_the_press_timeout_and_aborts():
    """[ba1256], 2026-12-01: the hold is capped short (default 5 s), then lift and abort. A start already on the surface
    (the belt 1 mm over the start) never tares, so it never trips: it must stop within press_timeout_s of pressing, lift
    from the measured travel, and skip the touches after it."""
    from robot_skills.skills.calibrate.touch_off import Touch

    spec = _spec(samples=1, touches=(Touch("t000", (0.2, 0.0, 0.010)), Touch("t001", (0.2, 0.0, 0.010))),
                 travel_z_m=0.0005)      # cross 0.5 mm above the start: the tool reaches the belt before any free air
    assert spec.press_timeout_s == 5.0
    plant = _Slide(0.0103, seed=3)
    c, rows = _run_rows(spec, plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "press_timeout"
    assert len(c.calls) == 1 and any(e["kind"] == "abort" for e in c.events)
    descent = [r for r in rows if r[1] == "descend"]
    pressing = [r for r in descent if r[4] > 0.05]
    assert pressing and pressing[-1][0] - pressing[0][0] <= 5.0 + 0.5, "pressed longer than the press timeout"
    lift = [r for r in rows if r[1] == "lift"]
    assert lift and max(r[4] for r in lift) <= max(r[4] for r in descent) + 1e-9


def test_the_contact_is_read_from_the_press_not_from_the_hold_after_the_trip():
    """UR5e post touches (2026-12-01): a hard surface stops the tool within ~3 exchanges, then the hold after the trip
    drops the push (the force reads ~-18 N). The selection's centred mean pulled those post-trip readings onto the trip's
    own samples, found no loaded stretch, and fell back to the 0.3 s tail of free-air travel: 0.2-0.6 mm early."""
    from robot_skills.skills.calibrate.touch_off import contact_travel

    rng = np.random.default_rng(7)
    dt, speed, s0 = 0.01, 0.005, 0.025
    t = np.arange(0.0, 5.5, dt)
    s = np.minimum(speed * t, s0)
    force = 0.6 * rng.standard_normal(t.size)
    hit = int(np.argmax(s >= s0))
    press = [2.1, 2.0, 4.1, 4.7]
    trip = hit + len(press) - 1
    force[hit:trip + 1] = press
    force[trip + 1:] = -18.0
    tared = np.arange(t.size) < trip - 1
    trace = {"stopped_by": "force", "force_n": force.tolist(), "s_m": s.tolist(), "tared": tared.tolist(),
             "trip_index": trip, "t_s": t.tolist()}
    travel = contact_travel(trace)
    assert abs(travel - s0) < 1e-4, f"contact read {(travel - s0) * 1e3:+.3f} mm off"


def test_a_leg_into_a_touch_passes_through_its_vias():
    """The touch-scene planner routes a leg around a post with vias: the approach must command each via point in order
    (joint moves through them), then the touch reads as before."""
    from robot_skills.skills.calibrate.touch_off import Touch, TouchOffController, TouchOffSpec

    vias = ((0.26, 0.05, 0.03), (0.23, -0.04, 0.025))
    spec = _spec(samples=1, touches=(Touch("t000", (0.2, 0.0, 0.010)), Touch("t001", (0.21, 0.0, 0.010), via_xyz_m=vias)))
    again = TouchOffSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again == spec and again.touches[1].via_xyz_m == vias
    c = TouchOffController(_copy(), spec, NAMES)
    plant = _Slide(0.0004, seed=5)
    t, effort, commanded = 0.0, plant.effort(0.0), []
    x, y = 0.2, 0.0
    while not c.done and t < 120:
        cmd = c.step(t, {"x_slide": x, "y_slide": y, "z_slide": plant.z}, {"x_slide": 0.0, "y_slide": 0.0, "z_slide": effort})
        if cmd is None:
            break
        x, y = cmd.position["x_slide"], cmd.position["y_slide"]       # x, y follow their command (no friction)
        commanded.append((cmd.touch, cmd.phase, x, y, cmd.position["z_slide"]))
        effort = plant.effort(t)
        t += 0.02
        plant.step(t, cmd.position["z_slide"], cmd.feedforward["z_slide"])
    leg = [r for r in commanded if r[0] == "t001" and r[1] == "approach"]
    hits = [min(range(len(leg)), key=lambda i, v=v: math.dist(leg[i][2:], v)) for v in vias]
    assert all(math.dist(leg[i][2:], v) < 1e-9 for i, v in zip(hits, vias)), "the leg must pass through each via"
    assert hits == sorted(hits), "in order"
    assert len(c.calls) == 2 and c.calls[1]["out"]["stopped_by"] == "force"


# ---- setup-routines-fixes (2026-12-06): the conveyor sim's seed 23 pressed the belt unread / never broke away ----
# On the bam_fb_v2 contact twin, 9 of seed 23's 26 conveyor touches stopped on press_timeout: b12 / rs0 never left the start
# (the tool held 3.9 mm above its command by friction, the breakaway bound only 5.9 mm of lead), b11 / b14 / b15 / rt1 / rs1
# rode a free-air lead of 4.4 mm into max_force_n / k = 4.7 mm, so the press on the belt added 0.3 mm (~0.4 N) and never
# reached the 0.35 N.m trip. The force bounds counted the lead friction and the model take in free air as force on the surface.

def _friction_spec(**overrides):
    # the slide's friction takes 2 N (5 mm of lead at KP_N_M); the trip needs 1.5 N on the surface
    base = dict(samples=1, servo_stiffness_n_m=KP_N_M, stop_residual_nm={"z_slide": 1.5}, push_force_n=2.5,
                max_force_n=3.0, breakaway_force_n=3.0, sample_timeout_s=60.0)
    return _spec(**{**base, **overrides})


# WHY ROOM_N (homing-fixes, 2026-12-09): max_force_n / k is an absolute ceiling, so the relative bounds only help while
# friction's 2 N plus the 2.5 N push fit under it; at the 3 N max these tests first used, the press honestly cannot trip
# (test_a_ceiling_with_no_room_over_friction_stops_on_the_press_timeout).
ROOM_N = FRICTION_N + 2.5


def test_a_ceiling_with_no_room_over_friction_stops_on_the_press_timeout():
    """max_force_n 3 N over 2 N of friction leaves the press 1 N, under the 1.5 N trip: the touch must NOT raise its own
    ceiling to read the belt - it stops on the press timeout, the belt never seeing more than max_force_n."""
    spec = _friction_spec()
    plant = _Slide(0.0, seed=4)
    c, rows = _run_rows(spec, plant)
    assert c.calls[0]["out"]["stopped_by"] == "press_timeout", c.calls[0]["out"]["stopped_by"]
    assert max(r[3] - r[2] for r in rows if r[1] == "descend") <= spec.lead("max") + 1e-9
    assert plant.peak_n <= spec.max_force_n + 0.2, f"peak {plant.peak_n:.2f} N"


def _descend_leads(rows):
    """Command minus tool in every descend exchange the controller decided: each descent's first row is the approach's last
    command (sent before the descent read anything), so it carries the leg's lead, not the descent's."""
    out, previous = [], None
    for r in rows:
        if r[1] == "descend" and previous == "descend":
            out.append(r[3] - r[2])
        previous = r[1]
    return out


def test_a_breakaway_under_the_friction_never_breaks_away_and_one_over_it_reads():
    """Round 2 (2026-12-10) replaced 'friction held at the start does not eat the breakaway bound': before the tool moves the lead
    is capped at breakaway / k, absolute (a tool that has not moved may be blocked). A 1.5 N breakaway under 2 N of friction never
    moves the tool - it stops on the press timeout, the lead never past 1.5 N / k; a 3 N one breaks away and reads the belt."""
    plant = _Slide(0.0, seed=4)
    spec = _friction_spec(breakaway_force_n=1.5, max_force_n=ROOM_N)
    c, rows = _run_rows(spec, plant)
    assert c.calls[0]["out"]["stopped_by"] == "press_timeout", c.calls[0]["out"]["stopped_by"]
    assert max(_descend_leads(rows)) <= spec.lead("breakaway") + 1e-9
    plant = _Slide(0.0, seed=4)
    c, rows = _run_rows(_friction_spec(breakaway_force_n=3.0, max_force_n=ROOM_N), plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "force", call["out"]["stopped_by"]
    assert abs((0.010 - call["contact_s_m"]) - plant.belt) < 1e-4


def test_free_air_lead_does_not_eat_the_push_bound():
    """Friction 2 N, push 2.5 N, the ceiling with room (4.5 N): a push counted from zero left the press 0.5 N, under the 1.5 N
    trip, so the tool pressed the belt unread until the press timeout. The push is force ABOVE the tared free-air lead, and
    the belt sees no more than it."""
    plant = _Slide(0.0, seed=4)
    c, rows = _run_rows(_friction_spec(max_force_n=ROOM_N), plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "force", call["out"]["stopped_by"]
    assert abs((0.010 - call["contact_s_m"]) - plant.belt) < 1e-4
    assert plant.peak_n <= 2.5 + 0.5, f"peak {plant.peak_n:.2f} N over the 2.5 N push"


def test_a_deep_belt_still_gets_its_push_past_the_free_air_lead():
    """The power-on sim's seed 23 b13 (2026-12-06, after the bounds moved above the free-air lead): the belt 19.9 mm into a 28 mm
    travel, 10.3 mm of free-air lead, so the push needed the command 39 mm along the path while the path's table ended at 31 mm
    (max_travel + 3 mm): the command froze at the table's end, the press added nothing, and the touch timed out on the belt. The
    table must reach as far as the bounds let the command lead the furthest tool."""
    plant = _Slide(-0.009, seed=4)                  # the belt 19 mm under the start, 1 mm short of the 20 mm travel
    c, rows = _run_rows(_friction_spec(max_force_n=ROOM_N), plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "force", call["out"]["stopped_by"]
    assert abs((0.010 - call["contact_s_m"]) - plant.belt) < 1e-4


def test_the_lead_never_exceeds_max_force_over_k_whatever_the_free_air_lead():
    """homing-fixes (2026-12-09, adversarial review): the spec says "lead <= max_force_n / k, always", and touch_off runs on
    the real arm. The branch credited the free-air lead up to leg_force_n / k ON TOP of max, a ceiling of (leg + max) / k -
    12 N / k at the defaults instead of 6 N / k, including a tool blocked by a surface at the start, whose 'free-air' hold
    is really the surface. A safety ceiling only tightens without Zach's sign-off: max_force_n / k is absolute, in every
    phase; the relative bounds (friction's lead not eating the push / breakaway) apply only UNDER it."""
    from robot_skills.skills.calibrate.touch_off import lead_bound

    for spec in (_friction_spec(leg_force_n=3.0), _friction_spec(), _spec(servo_stiffness_n_m=KP_N_M),
                 _friction_spec(breakaway_force_n=9.0)):
        ceiling = spec.lead("max")
        for free in (0.0, 0.002, 0.005, spec.lead("leg"), 0.02, 0.5):      # spec.lead("leg"): a start blocked by a surface
            for tared in (False, True):
                for broke in (False, True):
                    got = lead_bound(spec, free, tared=tared, broke=broke)
                    assert got <= ceiling + 1e-12, (spec.max_force_n, free, tared, broke, got, ceiling)
    # under the ceiling the tared push stays relative (friction's 2 mm of lead does not eat the push)
    spec = _friction_spec(max_force_n=6.0)
    assert lead_bound(spec, 0.002, tared=True, broke=True) == pytest.approx(0.002 + spec.lead("push"))
    # before breakaway no free-air credit (round 2, 2026-12-10): breakaway / k, absolute
    assert lead_bound(spec, 0.002, tared=False, broke=False) == pytest.approx(spec.lead("breakaway"))
    assert lead_bound(spec, 0.002, tared=False, broke=True) == pytest.approx(spec.lead("max"))


@pytest.mark.parametrize("belt_m, kw", [
    (0.0100, dict(breakaway_force_n=3.0, max_force_n=3.0, sample_timeout_s=5.0)),    # blocked at the start
    (0.0, {}),                                                                         # friction's free-air lead, then the belt
    (-0.009, {}),                                                                      # a deep belt under that lead
    (0.0, dict(max_force_n=4.5, leg_force_n=6.0)),
])
def test_every_descend_tick_leads_the_tool_by_at_most_max_force_over_k(belt_m, kw):
    """The same ceiling, end to end on the slide: in every descend exchange, command minus tool (along the approach) is at
    most max_force_n / k - blocked at the start, in friction's free air, tared, and pressing a deep belt."""
    spec = _friction_spec(**kw)
    plant = _Slide(belt_m, seed=4)
    c, rows = _run_rows(spec, plant)
    leads = [r[3] - r[2] for r in rows if r[1] == "descend"]
    assert leads, "the touch must descend"
    assert max(leads) <= spec.lead("max") + 1e-9, f"lead {max(leads) * 1e3:.3f} mm > {spec.lead('max') * 1e3:.3f} mm"
    # and the belt never sees more than max_force_n (+ the friction the PD must also beat to move the tool onto it)
    assert plant.peak_n <= spec.max_force_n + FRICTION_N + 0.2, f"peak {plant.peak_n:.2f} N"


class _BumpedSlide(_Slide):
    """A slide whose drive reads a short torque excursion in free air the way a press would NOT: more effort while the tool
    runs on (a press on a belt UNDER the tool takes effort away from the drive: delta = -J^T F n with F > 0)."""

    def __init__(self, *args, bump_n=2.5, bump_at_s=(4.0, 4.4), **kwargs):
        super().__init__(*args, **kwargs)
        self.bump_n, self.bump_at_s = bump_n, bump_at_s

    def effort(self, t):
        bump = self.bump_n if self.bump_at_s[0] <= t < self.bump_at_s[1] else 0.0
        return super().effort(t) + bump


@pytest.mark.xfail(strict=True, reason=(
    "open (setup-routines-fixes, 2026-12-06): gating both lines on a positive force along the normal fixed this slide and the "
    "seed 53 b12 free-air trip, but on the twin it rejected a genuine press (seed 23 b12, x 0.5 / y 0.26: the press read -0.83 N "
    "along the normal, so the touch timed out on the belt) - reverted; the fit's gross screen names such a trip instead"))
def test_a_residual_excursion_against_the_press_direction_is_not_a_contact():
    """The conveyor sim's seed 53 b12 (2026-12-06): the ungated line tripped in free air on C1's residual swinging the
    UNLOADING way (-0.47 N.m, the force estimate negative), 3.9 mm over the belt; the fit's screen threw it out, but a trip
    must mean the surface pushes back. Both lines judge only an excursion whose force along the approach's normal is positive."""
    plant = _BumpedSlide(-0.004, seed=6)
    c, rows = _run_rows(_spec(samples=1, ungated_stop_nm={"z_slide": 1.0}, sample_timeout_s=60.0), plant)
    call = c.calls[0]
    assert call["out"]["stopped_by"] == "force", call["out"]["stopped_by"]
    assert abs((0.010 - call["contact_s_m"]) - plant.belt) < 1e-4, f"read {0.010 - call['contact_s_m']:+.5f} m for {plant.belt}"


# ---- homing-fixes round 2 (2026-12-10, re-review): the cap before breakaway is breakaway / k, no free-air credit ----
# Main capped the lead before the tool breaks away at breakaway / k. c1e066e credited the start's hold lead (up to leg / k) on top,
# min(max, free + breakaway): the same at the newton defaults (breakaway = max = 6 N), looser wherever breakaway < max - TouchBelt's
# metres fallback (breakaway 4 / max 20 / leg 10 mm), bam_ws conveyor_cell_real.py (max_lead_m 0.012). The reviewer's slide with a
# wall at 12 mm and measure=False: main 5.0 mm, the branch 12.0-12.3 mm. Every earlier blocked-start test set breakaway = max.

@pytest.mark.parametrize("units", ("metres", "newtons"))
def test_a_tool_blocked_at_the_start_never_leads_past_breakaway_when_breakaway_is_under_max(units):
    from robot_skills.skills.calibrate.touch_off import lead_bound

    if units == "metres":                    # TouchBelt's fallback spec
        spec = _spec(samples=1, measure=False, breakaway_lead_m=0.004, max_lead_m=0.020, leg_lead_m=0.010, sample_timeout_s=10.0)
    else:
        spec = _spec(samples=1, measure=False, servo_stiffness_n_m=KP_N_M, breakaway_force_n=3.0, max_force_n=6.0, leg_force_n=6.0,
                     sample_timeout_s=10.0)
    assert spec.lead("breakaway") < spec.lead("max")
    for free in (0.0, 0.002, spec.lead("leg"), 0.05):
        assert lead_bound(spec, free, tared=False, broke=False) <= spec.lead("breakaway") + 1e-12, free
    plant = _Slide(0.0149, seed=3)          # a wall the approach leaves the tool resting on (2 N of friction holds it 5 mm
    c, rows = _run_rows(spec, plant)        # behind the start): blocked from the descent's first exchange, never breaks away
    leads = _descend_leads(rows)
    assert leads, "the touch must descend"
    assert max(leads) <= spec.lead("breakaway") + 1e-9, f"{units}: lead {max(leads) * 1e3:.2f} mm > breakaway {spec.lead('breakaway') * 1e3:.2f} mm"
