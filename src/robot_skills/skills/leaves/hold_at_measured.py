"""Hold the controller where the arm was measured this period: a one-sample trajectory at the measured joints, from
the next tick, with the measured state (a start from rest is checked against it).

SUCCESS when the controller took it; FAILURE when it refused it or there is no measurement (nothing is sent).

WHY (TWO_LOOPS.md 4.3, K8 accepted by dispatcher ruling R21: "that is 'the controller holds' in R20"; Zach,
2026-12-02, ruling R20): while the plant refuses writes (a trip) the controller's own clock runs on, so the first
write the plant accepts again would command a point the arm never reached. Re-held at the measured joints every
refused period, the first accepted write commands where the arm is.
"""

ID = "HoldAtMeasured"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "state": {"type": "JointState", "description": "measured joints of this period"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    import numpy as np
    from robot_msgs.trajectory import JointTrajectory
    from robot_skills.pick_loop.bt_parts import take_parts

    state = params.get("state")
    if state is None:
        return "FAILURE"
    jtc = params.get("jtc")
    measured_names = tuple(state.name)
    names = tuple(getattr(jtc, "joint_names", ()) or ()) or measured_names
    position = np.array([float(state.position[measured_names.index(name)]) for name in names])
    hold = JointTrajectory(t=np.array([0.0]), joint_names=names, positions=position[None, :],
                           velocities=np.zeros((1, len(names))))
    (controller,) = take_parts(params, USES)
    answer = controller.submit(hold, at_s=None, name=f"hold-{int(round(float(params['now_s']) * 1000.0))}",
                               measured=state)
    return "SUCCESS" if answer.accepted else "FAILURE"
