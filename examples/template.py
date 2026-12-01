"""Robot script template. Copy it; put your code under `with`.

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_skills --extra bt python examples/template.py

`preflight` loads the robot's last state and ticks tasks/trees/PreflightCheck.xml to completion: power cycled → re-home,
faulted → Recover to Ready, not calibrated → calibrate, not homed → home, script uses the camera → calibrate it once
(stops if the robot has none), scene not verified → scan (if the script uses a camera) and
verify, electrical not checked since a power cycle or reassembly → speed ramp. Then it runs your block and saves the
state stamped to ~/.local/share/robot_bt/<name>/ (a crash is saved as `faulted`, so the next launch recovers first).
Rebuilt or rewired the robot? `python3 -m robot_skills.tasks.preflight reassembled <name>` makes the next check ramp again.
"""

from robot_skills.tasks.preflight import preflight

ARM = None  # None: dry run on mocks. A driver (home, calibrate, execute_joint_trajectory, recover_to_ready) drives it.
USES = ()  # what the script uses beyond the arm: ("camera",) adds camera calibration + a camera scene scan
SCENE = None  # the deployment's collision-scene revision, e.g. "bam_fb_cell@r12"; None: the camera's, or skip

with preflight(ARM, "my_arm", uses=USES, scene_id=SCENE) as run:
    print(f"ready; pre-flight ran: {', '.join(run.ran) or 'nothing'}; move at time factor <= {run.speed}")
    # ---- your code here: move no faster than run.speed; run.mark(key=value) to leave a note for the next launch ----
