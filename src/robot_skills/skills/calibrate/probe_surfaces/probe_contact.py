"""MOVED to robot_probe.plan.probe_contact (2026-12-04). This module is that one under its old name, so every existing import
keeps working with the very same objects. WHY: surface probing became its own robot-sdk package, robot_probe (Zach,
2026-12-04: "make this a stable sub assembly ... add this as a package to robot-sdk"); robot_probe is a leaf and
robot_skills is outer, so robot_skills may import it. New code imports robot_probe directly.
"""

import sys

import robot_probe.plan.probe_contact as _moved

sys.modules[__name__] = _moved
