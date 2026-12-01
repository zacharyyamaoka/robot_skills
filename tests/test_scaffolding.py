"""Device-free proof for discovery, homing evidence, and nominal twin fixtures.

Run with the isolated command documented in twins.py.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping

import pytest

from purity import names_in
from twins import copy_for, open_devices, open_twin

from robot_skills.skills.home import homing_result
from robot_skills.skills.home.result import HomingResult
from robot_skills.skills.recover import Recover


def test_recover_discovers_a_lane_without_package_exports(tmp_path, monkeypatch):
    import robot_skills
    from robot_msgs.control import JointCommandSequence

    module_name = "robot_skills.test_recover_discovery"
    (tmp_path / "test_recover_discovery.py").write_text(
        "from robot_skills.skills.recover import Recover\n"
        "class TestRecovery(Recover):\n"
        "    @classmethod\n"
        "    def fits(cls, description, config, parameters=None):\n"
        "        return description == 'test discovery'\n"
        "    def __call__(self, description, config, parameters, start):\n"
        "        from robot_msgs.control import JointCommandSequence\n"
        "        from robot_msgs.control.primitives import Delay\n"
        "        return JointCommandSequence(joint_names=start.name, steps=(Delay(0.1),))\n",
        encoding="utf-8",
    )
    from robot_msgs.sensor import JointState

    monkeypatch.setattr(robot_skills, "__path__", [*robot_skills.__path__, str(tmp_path)])
    assert module_name not in sys.modules
    skill = Recover.for_robot("test discovery", None)
    assert type(skill).__module__ == module_name
    start = JointState(name=("elbow",), position=[0.2])
    assert isinstance(skill("test discovery", None, None, start), JointCommandSequence)


def test_ruler_detects_hardware_references_and_lazy_backend_imports():
    assert names_in("from robot_msgs.control import JointCommandSequence\n") == ([], [])
    assert names_in("def locate(hw):\n    return hw.HardwareInterface\n")[0]
    assert names_in("def build():\n    from sim2real.hardware import MujocoConfig\n")[1]


def test_one_sided_stop_preserves_seek_polarity_and_measured_run_frame():
    from robot_msgs.control import JointCommandController, JointCommandSequence, ServoState, helpers
    from robot_msgs.control.primitives import Command, Condition, Elapsed, Record, Reduce

    joint = "elbow"
    seek = helpers.find_hardstop(joint, -1, 0.1, 1.0, max_travel=0.5, define=0.25)
    reduction = seek[-1].reduce
    # A lower stop can have a positive angle in both coordinate frames.
    assert reduction.side == -1
    encoded = reduction.to_dict()
    assert Reduce.from_dict(encoded).side == -1
    encoded.pop("side")
    assert Reduce.from_dict(encoded).side is None

    sequence = JointCommandSequence(joint_names=(joint,), steps=(
        Condition((Elapsed(duration=0),), record=Record(joint, reduction.tag)),
        Command(seek[-1].commands, reduce=reduction),
    ))
    controller = JointCommandController((joint,))
    goal = controller.submit(sequence)
    controller.tick(ServoState(name=(joint,), position=[0.4], velocity=[0.0]), 0.01)
    report = controller.result(goal)
    assert report.hardstops[joint].side == -1

    result = homing_result(report)
    assert result.homed
    assert result.zero == {}
    assert result.stops.q_rad(joint, -1) == pytest.approx(0.4)
    assert result.stops.get(joint, +1) is None
    assert result.stops.sides[0].basis == "measured"


def test_midpoint_reports_two_measured_stops_and_legacy_unknown_side_stays_unknown():
    from robot_msgs.control.joint_command_controller import HardstopReport, JointCommandResult

    midpoint = HardstopReport("claw", (0.3, 1.5), 0.9, 0.0, 0.0, span=1.2)
    legacy = HardstopReport("wrist", (0.3,), 0.3, 0.0, 0.0)
    record = JointCommandResult("done", hardstops={"claw": midpoint, "wrist": legacy})
    result = homing_result(record)

    assert result.homed
    assert result.stops.q_rad("claw", -1) == pytest.approx(0.3)
    assert result.stops.q_rad("claw", +1) == pytest.approx(1.5)
    assert result.stops.span_rad("claw") == pytest.approx(1.2)
    assert result.stops.get("wrist", +1) is None
    assert result.stops.get("wrist", -1) is None
    assert result.evidence["hardstops"]["wrist"] is legacy


def test_unfinished_or_undefined_homing_preserves_evidence_without_success():
    from robot_msgs.control.joint_command_controller import HardstopReport, JointCommandResult

    touch = HardstopReport("elbow", (0.4,), 0.4, 0.0, side=-1)
    assert HomingResult(False, "old constructor", {}).stops is None
    for status in ("done", "aborted"):
        result = homing_result(JointCommandResult(status, hardstops={"elbow": touch}))
        assert not result.homed
        assert result.stops.q_rad("elbow", -1) == pytest.approx(0.4)
        assert result.evidence["hardstops"]["elbow"] is touch


sim = pytest.mark.skipif(
    importlib.util.find_spec("bam_rack_twin") is None,
    reason="twin fixtures use the rack-twin runtime documented in twins.py",
)


@sim
@pytest.mark.parametrize("name", ("fivebar", "ur5e", "fullarm_contact", "claw", "pendulum", "rack", "ur_wrist"))
def test_nominal_copy_has_joint_names_without_physical_transports(name):
    description, config = copy_for(name)
    assert description.name
    assert config.joints.names
    assert not config.transports.buses
    joints = getattr(description, "joints", None)
    if isinstance(joints, Mapping):
        assert set(config.joints.names) <= joints.keys()


@sim
def test_bam_copy_carries_nominal_targets_from_description_data():
    from robot_msgs.manipulation import NamedPose

    _, config = copy_for("fivebar")
    ready = config.components["ready_to_pick"]
    assert isinstance(ready, NamedPose)
    assert set(config.joints.names) <= set(ready.joint_names)
    assert config.components["home"].group == "fivebar"


@sim
@pytest.mark.parametrize("name", ("fivebar", "ur5e", "fullarm_contact", "claw", "pendulum"))
def test_twin_reports_truth_under_copy_joint_names(name):
    pytest.importorskip("mujoco")
    _, config = copy_for(name)
    with open_twin(name) as twin:
        observed = twin.read()
    assert twin.simulated
    assert observed.truth is not None
    assert observed.name == observed.truth.name == config.joints.names


@sim
def test_open_devices_keeps_addresses_and_hides_the_claw_world():
    pytest.importorskip("mujoco")
    from contextlib import ExitStack

    from sim2real.hardware import ClawWorld

    _, nominal = copy_for("claw")
    world = ClawWorld(encoder_offset_rad=0.28, item_width_m=0.019)
    devices = open_devices({"gripper": "claw"}, {"gripper": world})
    assert list(devices) == ["gripper"]
    with ExitStack() as opened:
        twin = opened.enter_context(devices["gripper"])
        state = twin.read()
    assert twin.joint_names == nominal.joints.names
    assert state.truth.meta["item_width_m"] == pytest.approx(0.019)
    assert float(state.position[0] - state.truth.position[0]) == pytest.approx(0.28)
