"""Pre-flight check before every script: ready whatever the last state, stamped state after, a crash recovers next."""

import json

import pytest
from bt_fakes import FakeArm

from robot_behaviour_tree import session as pf  # STATE_ROOT lives in the session
from robot_skills.tasks import preflight as tasks_preflight
from robot_skills.tasks.preflight import (
    NotReady,
    flag_reassembled,
    history,
    load_state,
    preflight,
)

RAMP = ("ExecuteJointTrajectory",) * 5 + ("SetElectricalChecked",)


class Arm(FakeArm):
    def __init__(self, *, recover_ok=True, faulted=False, scene=None, scene_ok=True, camera=None, **options):
        super().__init__(**({"power_cycled": False} | options))
        self.recover_ok, self.faulted, self.scene_ok = recover_ok, faulted, scene_ok
        if scene is not None:
            self.scan_scene = lambda: (self.calls.append(("scan",)), scene)[1]
        if camera is not None:  # what calibrate_camera() returns: an id, True, or False (calibration failed)
            self.calibrate_camera = lambda: (self.calls.append(("camera",)), camera)[1]

    def recover_to_ready(self):
        self.calls.append(("recover",))
        self.faulted = False
        return self.recover_ok

    def is_faulted(self):
        return self.faulted

    def verify_collision_scene(self, scene_id):
        self.calls.append(("verify", scene_id))
        return self.scene_ok


@pytest.fixture(autouse=True)
def state_root(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "STATE_ROOT", tmp_path)
    return tmp_path


def bb(name="arm"):
    return load_state(name)["bt"].blackboard


def kinds(arm):
    return [call[0] for call in arm.calls]


def ready(name="arm"):
    with preflight(Arm(), name):
        pass


def test_fresh_robot_calibrates_homes_and_ramps_then_second_launch_runs_nothing():
    arm = Arm()
    with preflight(arm, "arm") as run:
        assert run.ran == ("Calibrate", "Home", *RAMP) and run.speed == 1.0
    with preflight(arm, "arm") as run:
        assert run.ran == () and run.previous["bt"].blackboard["homed"] is True
    assert kinds(arm) == ["calibrate", "home"] + ["execute"] * 5
    assert [call[2] for call in arm.calls[2:]] == [0.1, 0.25, 0.5, 0.75, 1.0]
    assert len(history("arm")) == 2


def test_state_is_saved_with_a_timestamp(state_root):
    ready()
    [stamped] = history("arm")
    saved = load_state("arm")
    assert saved.header.stamp > 0 and saved.header.meta["saved_at"] in stamped.name
    assert json.loads(stamped.read_text()) == json.loads((state_root / "arm" / "latest.json").read_text())


def test_a_crashed_script_is_saved_faulted_and_the_next_launch_recovers_first():
    arm = Arm()
    with pytest.raises(ZeroDivisionError), preflight(arm, "arm"):
        raise ZeroDivisionError("division by zero")
    assert bb()["faulted"] is True and "ZeroDivisionError" in bb()["last_error"]
    arm.calls.clear()
    with preflight(arm, "arm") as run:
        assert run.ran == ("RecoverToReady", "ClearFaulted")
    assert arm.calls == [("recover",)] and bb()["faulted"] is False and bb()["homed"] is True


def test_robot_reporting_a_fault_recovers_even_when_the_saved_state_says_fine():
    ready()
    arm = Arm(faulted=True)
    with preflight(arm, "arm") as run:
        assert "RecoverToReady" in run.ran
    assert arm.calls == [("recover",)]


def test_power_cycle_rehomes_reramps_and_skips_recovery():
    with pytest.raises(RuntimeError), preflight(Arm(), "arm"):
        raise RuntimeError("tripped")
    arm = Arm(power_cycled=True)
    with preflight(arm, "arm") as run:
        assert run.ran == ("ClearElectricalChecked", "ClearHomed", "ClearFaulted", "ClearPowerCycleFlag", "Home", *RAMP)
    assert ("recover",) not in arm.calls


def test_failed_recovery_raises_not_ready_before_the_script_and_saves_the_state():
    arm = Arm(recover_ok=False, faulted=True)
    with pytest.raises(NotReady, match="recovery did not report measured Ready") as caught, preflight(arm, "arm"):
        pytest.fail("the script must not run on a robot that is not ready")
    assert caught.value.state_path.exists() and bb()["faulted"] is True


def test_electrical_ramp_stops_at_the_first_bus_trip_and_blocks_the_script():
    arm = Arm(unsafe_at=0.5)
    with pytest.raises(NotReady), preflight(arm, "arm"):
        pytest.fail("the script must not run after a bus trip")
    assert [call[2] for call in arm.calls if call[0] == "execute"] == [0.1, 0.25, 0.5]
    assert bb().get("electrical_checked") is not True


def test_flagged_reassembly_reruns_only_the_electrical_ramp():
    ready()
    flag_reassembled("arm")
    arm = Arm()
    with preflight(arm, "arm") as run:
        assert run.ran == RAMP


def test_scene_is_verified_once_per_scene_identity():
    arm = Arm()
    with preflight(arm, "arm", scene_id="cell:7"):
        pass
    with preflight(arm, "arm", scene_id="cell:7"):
        pass
    with preflight(arm, "arm", scene_id="cell:8") as run:
        assert run.ran == ("VerifyCollisionScene",)
    assert [call for call in arm.calls if call[0] == "verify"] == [("verify", "cell:7"), ("verify", "cell:8")]


def test_scene_verified_before_the_ramp_and_a_bad_scene_blocks():
    arm = Arm(scene_ok=False)
    with pytest.raises(NotReady), preflight(arm, "arm", scene_id="cell:7"):
        pytest.fail("the script must not run in an unverified scene")
    assert "execute" not in kinds(arm)


def test_camera_scan_supplies_the_scene():
    arm = Arm(scene="scan:42", camera="cam@1")
    with preflight(arm, "arm", uses=("camera",)) as run:
        assert "ScanScene" in run.ran and run.blackboard["verified_collision_scene"] == "scan:42"
    assert ("scan",) in arm.calls and ("verify", "scan:42") in arm.calls


def test_a_script_that_skips_the_camera_runs_no_camera_checks():
    arm = Arm(scene="scan:42", camera="cam@1")
    with preflight(arm, "arm") as run:
        assert not {"CalibrateCamera", "ScanScene"} & set(run.ran)
    assert "camera" not in kinds(arm) and "scan" not in kinds(arm)


def test_a_camera_script_calibrates_once_after_homing_and_before_the_scan():
    arm = Arm(scene="scan:42", camera="cam@1")
    with preflight(arm, "arm", uses=["camera"]) as run:
        assert run.ran.index("Home") < run.ran.index("CalibrateCamera") < run.ran.index("ScanScene")
        assert run.blackboard["camera_calibration"] == "cam@1"
    with preflight(arm, "arm", uses=["camera"]) as run:
        assert "CalibrateCamera" not in run.ran
    assert kinds(arm).count("camera") == 1


def test_a_camera_script_on_a_robot_without_a_camera_stops_before_the_script():
    with pytest.raises(NotReady, match="no camera"), preflight(Arm(), "arm", uses=("camera",)):
        pytest.fail("the script must not run without the camera it declared")


def test_a_failed_camera_calibration_blocks_the_script():
    with pytest.raises(NotReady, match="calibration failed"), preflight(Arm(camera=False), "arm", uses=("camera",)):
        pytest.fail("the script must not run with an uncalibrated camera")


def test_reassembly_or_a_moved_camera_recalibrates_it():
    arm = Arm(camera=True)
    for flag in (flag_reassembled, tasks_preflight.flag_camera_moved):
        with preflight(arm, "arm", uses=("camera",)):
            pass
        flag("arm")
        with preflight(arm, "arm", uses=("camera",)) as run:
            assert "CalibrateCamera" in run.ran
    assert kinds(arm).count("camera") == 3


def test_uses_is_per_script_and_a_typo_raises():
    with preflight(Arm(camera=True), "arm", uses=("camera",)):
        pass
    with preflight(Arm(camera=True), "arm") as run:
        assert not run.blackboard["uses"]
    with pytest.raises(ValueError, match="camra"), preflight(Arm(), "arm", uses=("camra",)):
        pass


def test_mark_leaves_a_note_for_the_next_launch():
    with preflight(Arm(), "arm") as run:
        run.mark(electrical_checked=False)
        assert run.speed == 0.1
    assert bb()["electrical_checked"] is False



def test_cold_scene_is_verified_after_rehoming_before_each_warmup():
    arm = Arm(power_cycled=True)
    with preflight(arm, "arm", scene_id="cell:7") as run:
        assert run.blackboard["verified_collision_scene"] == "cell:7"
    assert kinds(arm).index("acknowledge") < kinds(arm).index("home") < kinds(arm).index("verify") < kinds(arm).index("execute")


def test_missing_cold_boot_observation_cannot_clear_scene():
    arm = Arm(power_cycled=True)
    def unknown_after_ack():
        arm.detect_power_cycle = lambda: None
    arm.acknowledge_power_cycle = unknown_after_ack
    with pytest.raises(NotReady), preflight(arm, "arm", scene_id="cell:7"):
        pytest.fail("missing power observation")
    assert "verified_collision_scene" not in bb()
    assert "execute" not in kinds(arm)


def test_reboot_between_verification_and_motion_invalidates_scene():
    arm = Arm(power_cycled=True)
    def verify(scene):
        replies = iter([False, True])
        arm.detect_power_cycle = lambda: next(replies, True)
        return True
    arm.verify_collision_scene = verify
    with pytest.raises(NotReady), preflight(arm, "arm", scene_id="cell:7"):
        pytest.fail("stale scene at entry to the warmup")
    assert "verified_collision_scene" not in bb()
    assert bb()["homed"] is False and bb()["electrical_checked"] is False
    assert "execute" not in kinds(arm)



def test_new_scene_revision_before_motion_expires_previous_voltage_and_clearance():
    from robot_skills.skills.leaves.execute_joint_trajectory import tick

    arm = Arm()
    board = dict(verified_collision_scene="old", collision_scene_id="new", peak_bus_voltage_v=24.0)
    assert tick(board, {"robot": arm, "trajectory": "warmup_pick_place"}) == "FAILURE"
    assert not arm.calls and "verified_collision_scene" not in board and "peak_bus_voltage_v" not in board


def test_warm_home_uses_optional_independent_observation_and_rechecks_after_recovery():
    arm = Arm()
    arm.homing_reference_valid = lambda: True
    with preflight(arm, "arm"):
        pass
    arm.calls.clear()
    observations = iter([False, False])
    arm.homing_reference_valid = lambda: next(observations)
    with pytest.raises(NotReady), preflight(arm, "arm"):
        pytest.fail("a home that still disagrees with the driver cannot start the script")
    assert arm.calls == [("home",)]
