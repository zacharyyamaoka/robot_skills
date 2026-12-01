"""Skills: one capability each, a pure plan in and a result out (home, recover, calibrate, system_id, pick_place, verify).

Imports only vocabulary (robot_msgs, robot_models), never tasks/ or missions/ (tests/test_layers.py). A skill's face in a
behaviour tree is a leaf in `leaves/`, and a skill that is itself a tree (SpeedLadder, IdentifyMasses, ...) is in
`trees/`; robot_bt loads both from robot_skills' folder.
"""
