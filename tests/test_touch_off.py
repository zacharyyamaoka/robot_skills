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
    rig's measured J2 / C1 torque noise and the JMC cogging, a 50 Hz exchange with the boards' one-exchange torque lag."""
    from robot_msgs.control import ServoCommand  # noqa: F401  (the run's command type; imported for a clear skip)
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, Touch, TouchOffSpec, run_touch_off
    from sim2real.hardware import FullArmContactWorld
    from sim2real.sim.homing import fullarm_plant as stock
    from test_belt_plane import _FullArmProbe
    from twins import open_twin

    belt, xy = 0.0832, (0.205, 0.01)
    rd = _FullArmProbe()
    names = rd.joint_names
    start = (xy[0], xy[1], 0.082 + 0.008)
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
    spec = TouchOffSpec(touches=(Touch("t000", start),), stop_residual_nm=dict.fromkeys(watch, 0.35),
                        safety=SafetyTrip(load_nm=load, short_nm=short), speed_m_s=0.002, samples=2, max_travel_m=0.014)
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

    with open_twin("fullarm_contact", world) as hw:
        model = hw.backend.plant.rig.model
        model.geom_solref[model.geom(stock.BELT).id] = (0.006, 1.0)
        contact_seen = []
        c = run_touch_off(FiftyHz(hw), rd, spec, effort_filter=bus, max_s=60.0,
                          on_tick=lambda t, s, ctl: contact_seen.append(f"{stock.BELT}/hard_stop_3" in hw.backend.plant.belt_contacts()))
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
    plant = _Slide(belt, ripple_n=0.45, seed=4)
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
