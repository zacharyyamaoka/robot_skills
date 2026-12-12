"""A stdlib fake robot for robot_skills' BT tests (copied from robot_bt tests/test_robot_driver.py with the trees,
2026-12-01): records every call and advances its own clock by how long each call takes."""

from robot_behaviour_tree.run import BehaviorTree
from robot_msgs.behavior import BTState


class FakeArm:
    """A stdlib robot: records every call, advances its own clock by how long each call takes."""

    def __init__(self, *, power_cycled=True, home_ok=True, unsafe_at=None, tracking_deg=1.5, bus_v=25.0, raises_on=None):
        self.calls = []
        self.t = 1_000_000.0
        self.power_cycled = power_cycled
        self.home_ok = home_ok
        self.unsafe_at = unsafe_at  # a time factor at which the bus over-volts
        self.tracking_deg = tracking_deg
        self.bus_v = bus_v
        self.raises_on = raises_on

    def clock_s(self):
        return self.t

    def home(self):
        self.calls.append(("home",))
        self.t += 90.0
        return self.home_ok

    def calibrate(self):
        self.calls.append(("calibrate",))
        self.t += 30.0
        return True

    def execute_joint_trajectory(self, name, time_factor):
        self.calls.append(("execute", name, time_factor))
        if self.raises_on == name:
            raise RuntimeError("bus timeout")
        self.t += 6.0 / time_factor
        over = self.unsafe_at is not None and time_factor >= self.unsafe_at
        return {"ok": True, "peak_tracking_error_deg": self.tracking_deg, "max_tracking_error_deg": 8.0,
                "peak_bus_voltage_v": 30.0 if over else self.bus_v, "max_bus_voltage_v": 29.0}

    def detect_power_cycle(self):
        return self.power_cycled

    def acknowledge_power_cycle(self):
        self.calls.append(("acknowledge",))
        self.power_cycled = False


def cold(tmp_path, **extra):
    return BTState(tree_id="Bringup", blackboard={"power_cycle_flag": False, "homed": True, "calibrated": True,
                                                  "warmed_up": True, "last_active_s": 0.0, **extra})


def run_until_done(repo, tree_id, state, **options):
    """(result, actions that ran, the new state): the scripting API's three answers in one call."""
    bt = BehaviorTree(repo, tree_id, **options)
    bt.set_state(state)
    after = bt.run_until_done()
    return bt.result, list(bt.ran), after
