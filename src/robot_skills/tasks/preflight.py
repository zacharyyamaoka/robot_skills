"""Pre-flight check: before any robot script, tick PreflightCheck so the robot is ready; afterwards save stamped state.

    from robot_skills.tasks.preflight import preflight

    with preflight(ARM, "bam_fb") as run:   # last state in → recover / calibrate / home / scene / electrical
        ARM.execute_joint_trajectory("warmup_pick_place", run.speed)
                                            # out: state saved with a timestamp, also when the script raised

    python3 -m robot_skills.tasks.preflight reassembled bam_fb    # a person rebuilt it: the next check ramps again
    python3 -m robot_skills.tasks.preflight camera-moved bam_fb   # the camera was bumped: the next camera script recalibrates
    python3 -m robot_skills.tasks.preflight show bam_fb           # the last saved state and its history

WHY a task (Zach, 2026-12-01): "preflight check I would call like a task as it involves many skills". The tree is
`tasks/trees/PreflightCheck.xml` beside this file; robot_bt ticks it (robot_bt.session: load, tick, run, save).
`robot_bt.preflight` still re-exports this module for old scripts.

WHY (Zach, Nov 30 2026, "Pre run BT in scripting mode"; renamed "pre-flight checks" the same day): "prior to script you
can always just run the behaviour tree ... regardless of what its in it can get it ready for you to run it again", and
"one goal here is for me to stop having to tell the AI stuff ... instead of depending on soft AI context, now we make
the policy explicit". So the policy lives in the tree, and every script gets it from one line.

WHY save after, stamped, and a crash marks `faulted`: robot_bt.session's docstring (the generic half).
"""

from __future__ import annotations

from pathlib import Path

from robot_behaviour_tree import session as _session
from robot_behaviour_tree.run import bt_state_of
from robot_behaviour_tree.session import NotReady, Run, history, load_state, save_state, state_dir, with_blackboard

# The tree folder robot_bt loads: skills/ tasks/ missions/ of this package (PreflightCheck is in tasks/trees/).
TREES = Path(__file__).resolve().parents[1]
REPO = TREES  # WHY the old name too: robot_bt.preflight.REPO was the folder holding PreflightCheck
CAPABILITIES = ("camera",)  # what a script may declare in `uses`; each gates the pre-flight checks only it needs


def __getattr__(name: str):
    # WHY: STATE_ROOT is robot_bt.session's (one state folder for every session); read it live, not a stale copy
    if name == "STATE_ROOT":
        return _session.STATE_ROOT
    raise AttributeError(name)


def preflight(robot, name: str = "robot", *, uses: tuple[str, ...] | list[str] = (), scene_id: str | None = None,
              tree: str = "PreflightCheck", repo: str | Path = TREES, trace: bool = True):
    """Load `name`'s last state, tick `tree` (PreflightCheck) to completion, yield a `Run`, then save stamped state.

    `uses` declares the capabilities the script will use beyond moving the arm (see CAPABILITIES): `("camera",)` adds
    camera calibration and the camera scene scan; leave it empty and those are skipped. An unknown name raises
    ValueError, so a typo never silently skips a check. `robot=None` runs the leaves as mocks (dry run). `scene_id`
    names the current collision scene (the deployment's scene revision); a driver with `scan_scene()` can supply it
    from a camera instead. Raises `NotReady` when the tree fails, before your code runs. If your code raises, the
    state is saved with `faulted` = true and `last_error`, then the error propagates.
    """
    unknown = sorted(set(uses) - set(CAPABILITIES))
    if unknown:
        raise ValueError(f"unknown capabilities {unknown}; known: {list(CAPABILITIES)}")
    # WHY set every launch: `uses` belongs to this script, not to the robot, so the last script's never carries over.
    board = {"uses": sorted(set(uses))}
    if scene_id is not None:
        board["collision_scene_id"] = scene_id
    return _session.session(robot, name, repo=repo, tree=tree, blackboard=board, trace=trace)


def flag_reassembled(name: str) -> Path:
    """A person rebuilt or rewired the robot: the next pre-flight check ramps electrical (and recalibrates a used camera)."""
    return save_state(with_blackboard(load_state(name), "PreflightCheck", electrical_checked=False,
                                      camera_calibration=None), name, note="flagged reassembled")


def flag_camera_moved(name: str) -> Path:
    """The camera was bumped or re-mounted: the next pre-flight check of a camera script recalibrates it."""
    return save_state(with_blackboard(load_state(name), "PreflightCheck", camera_calibration=None), name,
                      note="flagged camera moved")


def main(argv: list[str] | None = None, prog: str = "python3 -m robot_skills.tasks.preflight") -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    parser.add_argument("verb", choices=["show", "reassembled", "camera-moved"])
    parser.add_argument("name")
    args = parser.parse_args(argv)
    if args.verb == "reassembled":
        print(f"electrical re-check (and camera recalibration) flagged: {flag_reassembled(args.name)}")
        return 0
    if args.verb == "camera-moved":
        print(f"camera recalibration flagged: {flag_camera_moved(args.name)}")
        return 0
    state = load_state(args.name)
    board = dict(bt_state_of(state).blackboard)
    print(json.dumps({"saved_at": state.header.meta.get("saved_at"), "note": state.header.meta.get("note"),
                      "blackboard": board, "history": [p.name for p in history(args.name)]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CAPABILITIES", "NotReady", "REPO", "Run", "TREES", "flag_camera_moved", "flag_reassembled", "history",
           "load_state", "preflight", "save_state", "state_dir"]
