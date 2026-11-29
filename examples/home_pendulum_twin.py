"""Home the CAN 11 pendulum on its TWIN, written the way Zach sketched it (Daily Note 2026-11-29, "# Homing Robots"):

    seq = HomePendulumArm()
    controller.(seq)
    hw = HardwareInterface.from_robot_description(rd)
    for ...:
        command, ... = controller.tick()
        hw.pendulum.write(command)
        servo_state = hw.pendulum.read()

Every name below is the stock one: the skill is robot_skills' `HomePendulumBottom` (picked by `Home.for_robot`), the controller is
robot_msgs' `JointCommandController`, the box is robot_msgs' `HardwareInterface.from_robot_description` on sim2real's `MujocoConfig`.
The loop is the same one `robot_msgs.control.run_sequence` runs; it is spelled out here on purpose, so the three tiers are visible.

Device-free: the backend is MuJoCo; nothing opens a serial port, CAN, a bus lock, arm-hold or rackq. The twin's bottom is moved to a
HIDDEN angle the skill never sees, and the script checks the found zero against it.

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_msgs/src:/home/bam/sim2real/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python /home/bam/robot_skills/examples/home_pendulum_twin.py
"""

from __future__ import annotations

import dataclasses
import math
import sys
import time

from bam_rack_twin import schedule
from bam_rack_twin.description import station_description
from robot_msgs.control import HardwareInterface, JointCommandController
from sim2real.hardware import pendulum
from sim2real.hardware.mujoco import MujocoConfig

from robot_skills import Home, homing_result

HIDDEN_BOTTOM_DEG = 3.7  # where the twin's bottom really is; the skill is never told
START_DEG = 5.0  # the pendulum starts hanging this far from it (inside the friction band)

# --- what the robot is: its description (priors only) and this copy's config (CAN 11, joint "hinge")
rd = station_description(pendulum.CAN_ID)
config = pendulum.ROBOT_CONFIG

# --- the skill: pure, returns a JointCommandSequence. No hardware in sight.
home = Home.for_robot(rd, config)  # -> HomePendulumBottom for one joint hanging under gravity
seq = home(rd, config)

# --- the box: CAN 11's twin of record, with its bottom moved to the hidden angle
_label, twin = schedule.record_twin(pendulum.CAN_ID)
twin = dataclasses.replace(twin, gravity_bottom_rad=math.radians(HIDDEN_BOTTOM_DEG))
hw = HardwareInterface.from_robot_description(
    rd, MujocoConfig(initial_rad=math.radians(HIDDEN_BOTTOM_DEG + START_DEG)), config=config, parameters=twin
)

# --- the controller: plays the plan, one tick at a time
controller = JointCommandController(hw.joint_names)
goal = controller.submit(seq)

started = time.perf_counter()
steps = []
with hw:
    servo_state = hw.read()
    while controller.status == "executing":
        tick = controller.tick(servo_state, hw.period_s)
        hw.write(tick.command, tick.defines)
        servo_state = hw.read()
        step = tick.log.get("step")
        if step and (not steps or steps[-1] != step):
            steps.append(step)

result = homing_result(controller.result(goal))
truth_deg = math.degrees(float(servo_state.truth.position[0]) - math.radians(HIDDEN_BOTTOM_DEG))
reads_deg = math.degrees(float(servo_state.position[0]))

print(f"skill        {type(home).__name__}  ({len(seq.primitives)} primitives, {len(steps)} steps)")
print(f"backend      {hw.backend_name}  period {hw.period_s * 1e3:.1f} ms")
print(f"controller   {controller.status}  after {float(servo_state.header.stamp):.1f} s of robot time, {time.perf_counter() - started:.1f} s wall")
print(f"homed        {result.homed}  {result.detail}")
print(f"found zero   {math.degrees(next(iter(result.zero.values()))) - HIDDEN_BOTTOM_DEG:+.4f} deg from the hidden bottom")
print(f"now reads    {reads_deg:+.4f} deg, truly {truth_deg:+.4f} deg from the bottom (error {reads_deg - truth_deg:+.4f} deg)")
sys.exit(0 if result.homed and abs(reads_deg - truth_deg) < 0.1 else 1)
