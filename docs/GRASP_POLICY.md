# The grasp policy: `select_grasps`

```python
from robot_skills.pick_loop import select_grasps, RobotState, GraspScene, SelectParams

verdicts = select_grasps(proposals, robot_state, kinematics, scene, params)   # every proposal, best first
best = next(v for v in verdicts if v.chosen)
```

Code: `src/robot_skills/pick_loop/grasp_select.py`. `grasp_rank.rank()` is now a thin wrapper over it, held to its
pre-refactor output bit for bit (`tests/test_grasp_select.py`, golden JSON written by 9b9110a's `rank()`).
Viewer: `examples/grasp_selection/run_viewer.sh` (see its README section below).

## Why this API

- **One pure function, everything in, nothing kept.** Before, the policy was `rank()` plus a `reachable` callback the
  planner bound: a bool, its reason thrown away, and each arm wrapped it differently (five-bar: score-only + a 20 mm reach
  map + a planner precheck; UR: its own far-half sampler). Same inputs now give the same verdicts, so a viewer or a test
  can replay a recorded look and show *why*.
- **Every proposal comes back** (`GraspVerdict`): rank, detector score, raw and weighted terms, total, `verdict`
  (`chosen` / `eligible` / `rejected`), the reason and its kind (`class`, `ik`, `leaves_reach`, `near_start`), the IK answer.
  A dropped grasp is a row with a reason, never silence.
- **Kinematics is the only robot-specific input**: `Kinematics.ik(pose, seed=) -> IkResult` for ONE grasp pose, with a
  failure mode (`no_solution`, `out_of_reach`, `joint_limit`, `wrist_yaw_wrap`, `collision`) plus the robot's own words.
  Zach: "the behaviour tree is robot-independent; each robot implements its own skills, the only thing that differs is
  FK/IK." Everything else an arm used to bind differently is a value in `SelectParams` (`min_gap_m`, `symmetric_jaws`,
  `allowed_classes`, `class_priority`, weights, `arm_speed_m_s`, `choose`).
- **`check_grasp_ik` defaults on** so an unreachable grasp is rejected here with its reason instead of costing a planning
  refusal later; turn it off once the workspace is trusted. `symmetric_jaws` tries the pose turned 180 deg about its
  approach axis when the pose itself fails (both arms' planners already do this).
- Scene (`GraspScene`: misses, tries per object, belt axis / exit) and robot state (`RobotState`: clock, TCP, joints =
  the IK seed) are separate arguments because they change at different rates from the knobs.

## What it does, in order

| step | rule | source |
|---|---|---|
| 1. hard filters (first fail wins) | class not allowed -> IK at the grasp pose (+ twin) -> a refused plan at the same spot and jaw line (`scene.refused`) -> leaves the reach before the arm arrives -> within `min_gap_m` of where the pick starts | `_select_rejection` |
| 2. ten terms, each in [-1, 1], weighted | quality (detector score clamped to [0, 1]) 1.0, class priority 0.5, fifo (downstream) 0.5, top (height) 0.3, travel -0.3, near a past miss -1.0, same object tried -0.7, staleness -0.2, crowding -0.3, belt time margin 0.3 | `RankWeights`, `_ranked` |
| 3. relative terms | fifo, top, travel normalise over the proposals that passed step 1 | `_ranked` |
| 4. order | rejected last, then total, ties by object id then input order | `_ranked` |
| 5. chosen | the first `choose` passing rows | `select_grasps` |

## Refused plans: an input, because the function keeps nothing

The planner's trajectory step can refuse a grasp IK passed (a transit through the pile, a tray wall on the descent). select_grasps
remembers nothing, so unless the caller says so, the same grasp comes back first on the next look. That stalled the UR5e on
pick_loop_agent bd55452 (seed 5: 2.8 attempts/min, 4,956 identical "claw at t=0.46s z=1.028 under scene top 1.035 [transit]").
The caller feeds each refusal back:

```python
from robot_skills.pick_loop import GraspScene, RefusedPlan
from robot_skills.pick_loop.grasp_select import grasp_yaw

refusal = RefusedPlan(xyz=candidate.xyz,                     # the refused proposal's GraspCandidate.xyz (base frame, m)
                      t_s=start.stamp_s,                     # when, on RobotState.now_s's clock (s)
                      reason=result.message,                 # the planner's words, shown in the verdict
                      yaw_rad=grasp_yaw(candidate.grasp.pose))  # its jaw line; None = every yaw at that spot
scene = GraspScene(failed=..., attempts_by_object=..., refused=tuple(recent_refusals))
```

A proposal within `SelectParams.refused_radius_m` (0.02 m, 3D) of a refusal's `xyz`, its grasp frame's x axis within
`refused_yaw_deg` (20 deg, mod 180) of `yaw_rad`, and the refusal younger than `refused_memory_s` (10 s) is rejected
(`reject_kind == "refused"`, reason "its plan was refused N s ago: <reason>"); the next-best grasp wins. Refusals older
than the memory are ignored, so the caller may keep a plain rolling list. Matching is by place, not object id (ids change per
look). Proof: `examples/grasp_selection/tools/refusal_stall.py` on the recorded seed-5 world at t = 60 s reproduces the run's
exact refusal on 8 of 8 looks without feedback; with it, look 2 chooses a different grasp (301, 68, 972 mm) and its whole
pick plans.

## What each arm bound before (left unchanged in pick_loop_agent)

- **Five-bar** (`pick_loop_agent/src/pick_loop_agent/pick20/fivebar.py:694` `FivebarParts.rank`): `rank()` on score alone
  (`rig_rank.py` `score_only`, `reachable=None`), or with `--tray-mm` the `ReachMap` (`fivebar.py:1042`, a 20 mm grid of
  the planner's whole pick core) as `reachable`; then rows within 40 mm (`NEXT_GAP_M`) of the start rejected, then the head
  of the list prechecked by `planner.pick_waypoints` until one plans ("no yaw admits the grasp").
- **UR5e** (`pick20/parts.py:232` `Pick20Parts.rank`): not `grasp_rank` at all - bam_pick_worlds' `GraspSource.order`
  (an object drawn uniformly, a grasp on it by score x quality, recent repeats down-weighted) over the far half of the
  tray, wall-free grasps only, 120 mm from the start (`min_gap_m`), the head prechecked by a whole plan.

## What the census found (20 recorded looks per arm, h2h seed 7)

- **Five-bar: 149 of 367 proposals (41 %) fail IK at their grasp pose, every one on J1's pan range [-30, 0] deg**
  (`full_arm_pan.J1_PAN_RANGE_RAD`, PEP 0048, 2026-11-13: "one gravity side"): 124 need J1 > 0 (median +15, up to +27
  deg), 25 need J1 < -30 (to -36 deg). 43 of the 218 that pass do so only through the jaw-symmetric twin. The run's own
  reach map (the whole pick core) accepts 154; 152 of those are IK-OK here, so ~66 more die on the planner's descent /
  lift / fit checks, not on the grasp pose.
- **UR5e: 2239 of 2239 pass**, matching the cell's own `ik_on_branch` on every one.
- **Detector scores are not in [0, 1]**: UR median 1.9 (72 % over 1, max 27.6), five-bar 34 of 367 over 1 (max 28.7), so
  the quality term saturates at 1 and stops telling grasps apart.

## Ideas to improve it

1. **Normalise the detector score per detector** (rank or a fitted squash) before the quality term; today a 2.0 and a 27.6
   are both 1.0 and the five-bar's one huge score always wins.
2. **Question J1's [-30, 0] deg pan range** before anything else on the five-bar: it alone rejects 41 % of proposals; the
   CAD stops are +-90 deg and the bench admits [-90, 0]. Widening it to the other gravity side is a PEP-sized decision for
   Zach, not a policy weight.
3. **Grow `Kinematics` from "the grasp pose" to "the pick core"** (above, grasp, lift) as an optional second method, so the
   66 grasp-pose-OK-but-core-refused five-bar proposals are rejected with their reason in the same table instead of by a
   reach-map lookup or a precheck.
4. **Make the UR's far-half / object-uniform sampler a scoring term** (`region`, `object_diversity`) so both arms run the
   same function and only weights differ.
5. **IK on the drifted pose and the arm's ETA** are already in; feed the belt's real speed and exit so `time_margin`
   is non-zero on a moving belt.
6. **Batch IK** (`ik_many(poses)`): robot_reach's solvers are batched; one call per look instead of per proposal.
7. Move each `Kinematics` adapter (examples/grasp_selection/kinematics.py) into its arm's own package.

## The viewer

```bash
/home/bam/bam_ws/src/core/robot_skills/examples/grasp_selection/run_viewer.sh --port 8815
```

`--looks FOLDER` loads any folder of `robot_skills/grasp_look/1` JSON (the stock set is `examples/grasp_selection/looks/`:
four five-bar and two UR5e looks from the h2h seed-7 runs). New looks: `tools/extract_fivebar_looks.py` and
`tools/extract_ur5e_looks.py` (each docstring has its environment). `ik_census.py LOOKS` prints the failure breakdown.

How the looks were made: the runs did not record the proposals' scores or widths, so each extractor re-runs the arm's own
detector read-only on the recorded frame. UR5e: the cell's 128 x 96 depth is the whole detector input; every recorded
proposal is reproduced to the micrometre. Five-bar: the run's items-hidden background render was not recorded, so the
background is the bound belt plane through the recorded camera; rebuilt proposals sit a median 4 mm (p90 30 mm) from the
recorded ones.
