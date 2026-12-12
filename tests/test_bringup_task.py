"""Recovery and homing results gate bring-up and any optional scene verification."""

import pytest

from robot_skills.tasks.bringup import collision_scene_is_verified, run_bringup
from robot_behaviour_tree.run import power_cycled
from robot_msgs.behavior import BTState
from robot_msgs.robot import RobotState

from robot_skills.tasks.preflight import TREES as REPO
from bt_fakes import FakeArm


class RecoveryArm(FakeArm):
    def __init__(self, *, recover_ok=True, scene_ok=True, reboot_during_verification=False, **options):
        super().__init__(**({"power_cycled": False} | options))
        self.recover_ok = recover_ok
        self.scene_ok = scene_ok
        self.reboot_during_verification = reboot_during_verification

    def recover_to_ready(self):
        self.calls.append(("recover",))
        return self.recover_ok

    def verify_collision_scene(self, scene_id):
        self.calls.append(("verify", scene_id))
        self.power_cycled = self.reboot_during_verification
        return self.scene_ok


def test_recover_and_home_are_sufficient_to_resume_testing(tmp_path):
    arm = RecoveryArm()
    before = RobotState(components={"bt": BTState(tree_id="Bringup", blackboard={
        "homed": True, "warmed_up": True, "verified_collision_scene": "cell:10",
    })})
    result = run_bringup(REPO, before, robot=arm, trace=tmp_path / "trace.jsonl")
    assert result.result == "SUCCESS"
    assert arm.calls == [("recover",), ("home",), ("acknowledge",)]
    assert result.bt_state.blackboard["homed"] is True
    assert result.bt_state.blackboard["warmed_up"] is False
    assert not collision_scene_is_verified(result.state, "cell:10")
    assert collision_scene_is_verified(before, "cell:10")


@pytest.mark.parametrize(("options", "calls"), [
    ({"recover_ok": False}, [("recover",)]),
    ({"recover_ok": {"ready": False}}, [("recover",)]),
    ({"home_ok": False}, [("recover",), ("home",)]),
    ({"home_ok": {"homed": False}}, [("recover",), ("home",)]),
])
def test_failed_recovery_or_homing_stops_before_verification(tmp_path, options, calls):
    arm = RecoveryArm(**options)
    before = BTState(tree_id="Bringup", blackboard={
        "homed": True, "warmed_up": True, "verified_collision_scene": "cell:10",
    })
    result = run_bringup(REPO, before, robot=arm, scene_id="cell:10")
    assert result.result == "FAILURE" and arm.calls == calls
    state_path = tmp_path / "previously-verified.json"
    before.save(state_path)
    result.state.save(state_path)
    after = BTState.load(state_path)
    assert after.blackboard["homed"] is False
    assert not collision_scene_is_verified(after, "cell:10")


def test_verified_scene_only_applies_to_current_revision_until_reboot(tmp_path):
    arm = RecoveryArm()
    result = run_bringup(REPO, RobotState(), robot=arm, scene_id="cell:10/boot:22")
    assert result.result == "SUCCESS"
    assert arm.calls == [("recover",), ("home",), ("acknowledge",), ("verify", "cell:10/boot:22")]
    result.state.save(tmp_path / "arm.json")
    after = RobotState.load(tmp_path / "arm.json")
    assert collision_scene_is_verified(after, "cell:10/boot:22")
    assert not collision_scene_is_verified(after, "cell:11/boot:22")
    assert not collision_scene_is_verified(after, "cell:10/boot:23")
    rebooted = power_cycled(after)
    assert not collision_scene_is_verified(rebooted, "cell:10/boot:22")
    assert "verified_collision_scene" not in rebooted["bt"].blackboard


@pytest.mark.parametrize("options", [{"scene_ok": False}, {"reboot_during_verification": True}])
def test_failed_verification_never_leaves_clearance_evidence(options):
    arm = RecoveryArm(**options)
    before = BTState(tree_id="Bringup", blackboard={"homed": True, "verified_collision_scene": "cell:10"})
    result = run_bringup(REPO, before, robot=arm, scene_id="cell:10")
    assert result.result == "FAILURE"
    assert not collision_scene_is_verified(result.state, "cell:10")


def test_missing_verifier_is_refused_before_recovery():
    arm = RecoveryArm()
    arm.verify_collision_scene = None
    with pytest.raises(TypeError, match="verify_collision_scene"):
        run_bringup(REPO, RobotState(), robot=arm, scene_id="cell:10")
    assert arm.calls == []



@pytest.mark.parametrize("detected", [False, True])
def test_cold_bringup_homes_directly_without_a_recovery_driver(detected):
    arm = FakeArm(power_cycled=detected)
    result = run_bringup(REPO, RobotState(), robot=arm, cold_start=not detected)
    assert result.result == "SUCCESS"
    assert arm.calls == [("home",), ("acknowledge",)]
    assert result.bt_state.blackboard["homed"] is True
    assert result.bt_state.blackboard["power_cycle_flag"] is False


def test_cold_homing_failure_cannot_fall_back_to_warm_recovery():
    arm = RecoveryArm(home_ok=False)
    result = run_bringup(REPO, RobotState(), robot=arm, cold_start=True)
    assert result.result == "FAILURE"
    assert arm.calls == [("home",)]
    assert result.bt_state.blackboard["homed"] is False
    assert result.bt_state.blackboard["power_cycle_flag"] is True
