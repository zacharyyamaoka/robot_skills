"""A grasp look on disk (``robot_skills/grasp_look/1`` JSON) -> select_grasps' inputs.

A look is one camera look's worth of the policy's input: the detector's proposals (pose, score, width, height), where the arm was,
the scene (items as boxes, the support plane, the tray) and the arm's own policy values (``params``). The tools/ extractors write them
from recorded runs; the viewer and ik_census read them here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import GraspPose

from robot_skills.pick_loop.grasp_select import FailedAttempt, GraspCandidate, GraspScene, RobotState, SelectParams

SCHEMA = "robot_skills/grasp_look/1"


@dataclass(frozen=True)
class Look:
    path: Path
    doc: dict
    proposals: tuple[GraspCandidate, ...]
    robot_state: RobotState
    scene: GraspScene
    params: SelectParams

    @property
    def robot(self) -> str:
        return self.doc["robot"]

    @property
    def name(self) -> str:
        return self.doc.get("name", self.path.stem)

    def proposal_doc(self, object_id: str) -> dict:
        return next(p for p in self.doc["proposals"] if p["object_id"] == object_id)


def load(path: str | Path, *, check_grasp_ik: bool = True) -> Look:
    path = Path(path)
    doc = json.loads(path.read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r}, expected {SCHEMA!r}")
    proposals = []
    for p in doc["proposals"]:
        grasp = GraspPose(pose=Pose.from_matrix(np.asarray(p["pose"], float)), width=float(p["width_m"]),
                          pre_grasp_width=p.get("pre_grasp_width_m"), score=float(p["score"]), object_id=p["object_id"])
        proposals.append(GraspCandidate(grasp=grasp, object_id=p["object_id"], class_id=p.get("class_id", "item"), score=float(p["score"]),
                                        xyz=tuple(float(v) for v in p["xyz"]), seen_s=float(p.get("seen_s", 0.0)),
                                        height_m=float(p.get("height_m", 0.0))))
    state = doc["robot_state"]
    robot_state = RobotState(now_s=float(state["now_s"]), tcp_xyz=tuple(float(v) for v in state["tcp_xyz"]),
                             joints=tuple(float(v) for v in state.get("joints", ())))
    scene_doc = doc.get("scene", {})
    scene = GraspScene(failed=tuple(FailedAttempt(tuple(f["xyz"]), f["object_id"], float(f["t_s"])) for f in scene_doc.get("failed", ())),
                       attempts_by_object=dict(scene_doc.get("attempts_by_object", {})))
    knobs = doc.get("params", {})
    params = SelectParams(check_grasp_ik=check_grasp_ik, min_gap_m=knobs.get("min_gap_m"), symmetric_jaws=bool(knobs.get("symmetric_jaws", True)))
    return Look(path, doc, tuple(proposals), robot_state, scene, params)


def folder(path: str | Path) -> list[Path]:
    """The look files under ``path`` (a folder, or one file), sorted by name."""
    path = Path(path).expanduser()
    return [path] if path.is_file() else sorted(p for p in path.glob("*.json") if not p.name.endswith("_summary.json"))
