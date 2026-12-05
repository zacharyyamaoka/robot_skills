"""The grasp policy as ONE pure function: every proposal in, every proposal back ranked, each with its verdict.

    verdicts = select_grasps(proposals, robot_state, kinematics, scene, params)
    best = next(v for v in verdicts if v.chosen)

WHY one function (Zach, 2026-12-05: "I want to SEE the grasp policy ... as one pure function"; "the behaviour tree is
robot-independent; each robot implements its own skills, the only thing that differs is FK/IK"): before this the choice
was `rank()` plus a hidden ``reachable`` callback the planner bound (one yes/no, its reason dropped), and each arm wrapped
it differently. Here everything is an argument and nothing is kept between calls: the same inputs give the same verdicts,
and a viewer can call it on a recorded look and show why each grasp won or lost. The one robot-specific input is
``kinematics`` (`Kinematics`: ``ik(pose, seed=...) -> IkResult``), the robot's IK for ONE grasp pose, with the failure
mode (`IkFailure`) instead of a bool.

What it does, in order (docs/GRASP_POLICY.md has the table):
1. hard filters, the first that fails is the reason: class not allowed -> IK at the grasp pose (``params.check_grasp_ik``;
   the jaw-symmetric twin, the pose turned 180 deg about its approach axis, when ``params.symmetric_jaws`` and the pose
   itself fails) -> a plan refused at the same spot and jaw line within ``params.refused_memory_s`` (``scene.refused``) -> leaves the reach before the arm arrives (a belt) -> too near where the pick starts
   (``params.min_gap_m``);
2. ten normalised terms, each weighted (`RankWeights`), summed; the relative ones (fifo, top, travel) normalise over the
   proposals that passed step 1;
3. rejected rows last, then the total, best first; ties by object id, then input order (never luck);
   the first ``params.choose`` passing rows are chosen.

`grasp_rank.rank()` is this function with the old callbacks (``RankContext.reachable`` / ``arm_eta_s``) adapted in; its
output is held to the pre-refactor floats by tests/test_grasp_select.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation import GraspPose

Vector = tuple[float, float, float]

# Staleness: drift = image age x (speed + this), so a static list still ages slowly (m/s).
STALENESS_FLOOR_SPEED_M_S = 0.02
# Drift at which the staleness term saturates at -1: about one jaw opening (m).
STALENESS_FULL_DRIFT_M = 0.05
# Neighbours inside the jaw footprint at which the crowding term saturates at -1.
CROWDING_FULL_COUNT = 3


# ---------------------------------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class GraspCandidate:
    """One proposal: the detector's grasp and what the policy reads about its object."""

    grasp: GraspPose  # pose in the robot base frame
    object_id: str
    class_id: str
    score: float  # detector quality, ~[0, 1]
    xyz: Vector  # object centre (base frame) at seen_s
    seen_s: float  # stamp of the image it came from
    height_m: float = 0.0  # top height above the support
    velocity_xyz: Vector = (0.0, 0.0, 0.0)
    neighbours_in_jaws: int = 0


@dataclass(frozen=True)
class FailedAttempt:
    xyz: Vector
    object_id: str
    t_s: float


@dataclass(frozen=True)
class RobotState:
    """Where the arm is when the policy runs: its joints (the IK seed), its TCP, the clock."""

    now_s: float
    tcp_xyz: Vector
    joints: tuple[float, ...] = ()


@dataclass(frozen=True)
class RefusedPlan:
    """A grasp whose MOTION the planner refused (not a miss: the arm never went). ``xyz``: the refused proposal's ``xyz`` (base
    frame, as GraspCandidate.xyz); ``t_s``: when, on RobotState.now_s's clock; ``reason``: the planner's words (PlanResult.message);
    ``yaw_rad``: ``grasp_yaw`` of its grasp pose (None: every yaw at that spot)."""

    xyz: Vector
    t_s: float
    reason: str = ""
    yaw_rad: float | None = None
    object_id: str = ""


@dataclass(frozen=True)
class GraspScene:
    """What the world adds beyond the proposals: past misses, tries per object, refused plans, the belt."""

    failed: tuple[FailedAttempt, ...] = ()
    # WHY (pick_loop_agent bd55452, 2026-12-05: the UR5e stalled on 2 of 4 seeds, 4,448 identical "[transit]" refusals on seed 5):
    # select_grasps keeps nothing, so the caller feeds back the plans its trajectory step refused; a proposal at the same spot and
    # jaw line is rejected for SelectParams.refused_memory_s and the next-best grasp wins
    refused: tuple[RefusedPlan, ...] = ()
    attempts_by_object: Mapping[str, int] = field(default_factory=dict)
    downstream_axis: Vector = (1.0, 0.0, 0.0)  # belt direction
    exit_coordinate_m: float | None = None  # along downstream_axis; None = static


@dataclass(frozen=True)
class RankWeights:
    quality: float = 1.0
    class_priority: float = 0.5
    fifo: float = 0.5
    top: float = 0.3
    travel: float = 0.3
    near_failure: float = 1.0
    near_failure_sigma_m: float = 0.05
    same_object: float = 0.7
    staleness: float = 0.2
    crowding: float = 0.3
    time_margin: float = 0.3
    time_margin_cap_s: float = 2.0


TERMS = (
    "quality", "class_priority", "fifo", "top", "travel", "near_failure",
    "same_object", "staleness", "crowding", "time_margin",
)


@dataclass(frozen=True)
class SelectParams:
    """The policy's knobs. Every arm-specific difference that is not kinematics is a value here."""

    weights: RankWeights = RankWeights()
    allowed_classes: frozenset[str] | None = None  # None = all
    class_priority: Mapping[str, float] = field(default_factory=dict)
    # WHY default on (Zach, 2026-12-05: "default on, so I can turn it off once the workspace is trusted"): a grasp the arm
    # cannot reach is rejected here, with the IK's reason, instead of costing a planning refusal later
    check_grasp_ik: bool = True
    # a parallel jaw closes the same at yaw and yaw + 180 deg: try the twin when the pose itself fails (hp's "psi, then psi
    # + 180 deg"; the UR's Robotiq is symmetric, the crab claw is treated so by its planner's yaw_candidates)
    symmetric_jaws: bool = True
    min_gap_m: float | None = None  # reject a grasp this near (xy) where the pick starts: the item in hand (UR 0.12, five-bar NEXT_GAP_M)
    arm_speed_m_s: float | None = None  # the arm's ETA = straight-line distance / this (belt time margin); None = 0
    choose: int = 1  # how many passing rows are marked chosen
    refused_radius_m: float = 0.02  # a proposal this near (3D) a refused plan's grasp is the same grasp
    refused_yaw_deg: float = 20.0  # ... and this near its jaw line (mod 180 deg; a refusal with no yaw matches every yaw)
    refused_memory_s: float = 10.0  # ... rejected for this long after the refusal (the pile moves; the plan may pass later)


# ---------------------------------------------------------------------------------------------------- kinematics


class IkFailure(str, Enum):
    """Why the arm cannot put its tool at one grasp pose. The robot's own words go in `IkResult.detail`."""

    NO_SOLUTION = "no_solution"  # the solver found nothing (and cannot say why)
    OUT_OF_REACH = "out_of_reach"  # the point is beyond the arm (a five-bar that cannot close, a UR beyond its sphere)
    JOINT_LIMIT = "joint_limit"  # a solution exists only past a joint's range
    WRIST_YAW_WRAP = "wrist_yaw_wrap"  # the wrist would have to turn past its stop to face this yaw
    COLLISION = "collision"  # the posture hits the arm itself or the cell


IK_FAILURE_LABELS = {
    IkFailure.NO_SOLUTION: "no IK solution",
    IkFailure.OUT_OF_REACH: "out of reach",
    IkFailure.JOINT_LIMIT: "joint limit",
    IkFailure.WRIST_YAW_WRAP: "wrist yaw past its range",
    IkFailure.COLLISION: "collision",
}


@dataclass(frozen=True)
class IkResult:
    """One IK answer: ``ok`` with the joints, or the failure mode and the robot's reason."""

    ok: bool
    joints: tuple[float, ...] = ()
    joint_names: tuple[str, ...] = ()
    failure: IkFailure | None = None
    detail: str = ""
    flipped: bool = False  # select_grasps: the jaw-symmetric twin (yaw + 180 deg) is what solved / is reported

    @property
    def label(self) -> str:
        return "OK" if self.ok else IK_FAILURE_LABELS.get(self.failure, "IK failed") if self.failure else "IK failed"


@runtime_checkable
class Kinematics(Protocol):
    """A robot's IK for one tool pose in its base frame (the grasp frame its planner uses). ``seed``: the joints now."""

    def ik(self, pose: Pose, *, seed: Sequence[float] | None = None) -> IkResult: ...


# ---------------------------------------------------------------------------------------------------- output


@dataclass(frozen=True)
class GraspVerdict:
    """One proposal's fate: where it ranked, every term, and why it was chosen or not."""

    rank: int  # 0 = best; rejected rows come after every passing one
    candidate: GraspCandidate
    total: float
    terms: Mapping[str, float]  # weighted term values, keys as RankWeights fields
    raw_terms: Mapping[str, float]  # the same terms before their weights, each in [-1, 1]
    chosen: bool
    rejected: str | None = None  # the hard filter's reason, None when it passed
    reject_kind: str | None = None  # "class" | "ik" | "refused" | "leaves_reach" | "near_start"
    ik: IkResult | None = None  # check_grasp_ik on: this grasp pose's IK answer
    time_margin_s: float | None = None  # belt only: seconds between the arm arriving and the item leaving the reach
    xyz_now: Vector = (0.0, 0.0, 0.0)  # the object centre at robot_state.now_s

    @property
    def detector_score(self) -> float:
        return self.candidate.score

    @property
    def verdict(self) -> str:
        return "chosen" if self.chosen else "rejected" if self.rejected is not None else "eligible"


# ---------------------------------------------------------------------------------------------------- the function


def select_grasps(
    proposals: Sequence[GraspCandidate],
    robot_state: RobotState,
    kinematics: Kinematics | None,
    scene: GraspScene = GraspScene(),
    params: SelectParams = SelectParams(),
) -> list[GraspVerdict]:
    """Every proposal, best first, each with its detector score, weighted terms, total and verdict (module docstring).

    ``kinematics`` may be None only with ``params.check_grasp_ik`` off. Pure: reads its arguments, keeps nothing."""
    proposals = list(proposals)
    if params.check_grasp_ik and kinematics is None:
        raise ValueError("select_grasps: check_grasp_ik needs a kinematics (or turn it off)")
    now_xyz = [_position_now(c, robot_state.now_s) for c in proposals]
    speed = params.arm_speed_m_s
    margins = _margins(
        proposals, now_xyz, scene.downstream_axis, scene.exit_coordinate_m,
        lambda i: 0.0 if not speed else _distance(now_xyz[i], robot_state.tcp_xyz) / speed,
    )
    iks: list[IkResult | None] = [None] * len(proposals)
    reasons: list[tuple[str, str] | None] = []
    for index, cand in enumerate(proposals):
        if params.check_grasp_ik:
            iks[index] = _ik_of(cand, now_xyz[index], robot_state, kinematics, params.symmetric_jaws)
        reasons.append(_select_rejection(cand, iks[index], margins[index], now_xyz[index], robot_state, params, scene))
    rows = _ranked(
        proposals, now_xyz, margins, [None if r is None else r[1] for r in reasons], now_s=robot_state.now_s,
        tcp_xyz=robot_state.tcp_xyz, class_priority=params.class_priority, failed=scene.failed,
        attempts_by_object=scene.attempts_by_object, downstream_axis=scene.downstream_axis, weights=params.weights,
    )
    out, chosen = [], 0
    for rank, (index, total, terms, raw) in enumerate(rows):
        reason = reasons[index]
        pick = reason is None and chosen < params.choose
        chosen += pick
        out.append(GraspVerdict(
            rank=rank, candidate=proposals[index], total=total, terms=terms, raw_terms=raw, chosen=pick,
            rejected=None if reason is None else reason[1], reject_kind=None if reason is None else reason[0],
            ik=iks[index], time_margin_s=margins[index], xyz_now=now_xyz[index],
        ))
    return out


def flipped_pose(pose: Pose) -> Pose:
    """The jaw-symmetric twin: the same pose turned 180 deg about its own z (the approach axis)."""
    from robot_msgs.geometry import Pose as _Pose

    return pose.compose(_Pose.from_xyz_rpy(0.0, 0.0, 0.0, 0.0, 0.0, math.pi))


def _ik_of(cand: GraspCandidate, xyz_now: Vector, state: RobotState, kinematics: Kinematics, symmetric: bool) -> IkResult:
    pose = cand.grasp.pose
    drift = tuple(n - o for n, o in zip(xyz_now, cand.xyz))
    if any(abs(d) > 0.0 for d in drift):  # a moving item: the grasp where the item is now
        pose = pose.shifted(*drift)
    seed = tuple(state.joints) or None
    first = kinematics.ik(pose, seed=seed)
    if first.ok or not symmetric:
        return first
    twin = kinematics.ik(flipped_pose(pose), seed=seed)
    if twin.ok:
        return _with(twin, flipped=True)
    return _with(first, detail=f"{first.detail} | yaw + 180 deg: {twin.label}: {twin.detail}".strip(" |"))


def _with(result: IkResult, **changes) -> IkResult:
    from dataclasses import replace

    return replace(result, **changes)


def grasp_yaw(pose: Pose) -> float:
    """The grasp frame's x axis as a heading in the base xy plane (rad): what RefusedPlan.yaw_rad holds, compared mod 180 deg."""
    m = pose.to_matrix()
    return math.atan2(float(m[1][0]), float(m[0][0]))


def _refusal_of(cand: GraspCandidate, refused: Sequence[RefusedPlan], now_s: float, params: SelectParams) -> RefusedPlan | None:
    """The newest refusal within memory at this proposal's spot and jaw line, or None."""
    if not refused:
        return None
    yaw = None
    for refusal in sorted(refused, key=lambda r: -r.t_s):
        if not 0.0 <= now_s - refusal.t_s <= params.refused_memory_s:
            continue
        if _distance(cand.xyz, refusal.xyz) > params.refused_radius_m:
            continue
        if refusal.yaw_rad is not None:
            yaw = grasp_yaw(cand.grasp.pose) if yaw is None else yaw
            if abs(math.remainder(yaw - refusal.yaw_rad, math.pi)) > math.radians(params.refused_yaw_deg):
                continue
        return refusal
    return None


def _select_rejection(cand: GraspCandidate, ik: IkResult | None, margin_s: float | None, xyz_now: Vector, state: RobotState,
                      params: SelectParams, scene: GraspScene | None = None) -> tuple[str, str] | None:
    if params.allowed_classes is not None and cand.class_id not in params.allowed_classes:
        return "class", f"class {cand.class_id!r} not allowed"
    if ik is not None and not ik.ok:
        return "ik", f"unreachable: {ik.label}" + (f" ({ik.detail})" if ik.detail else "")
    refusal = _refusal_of(cand, scene.refused if scene is not None else (), state.now_s, params)
    if refusal is not None:
        age = state.now_s - refusal.t_s
        return "refused", f"its plan was refused {age:.1f} s ago" + (f": {refusal.reason}" if refusal.reason else "")
    if margin_s is not None and margin_s < 0.0:
        return "leaves_reach", _leaves(margin_s)
    if params.min_gap_m is not None and math.hypot(xyz_now[0] - state.tcp_xyz[0], xyz_now[1] - state.tcp_xyz[1]) < params.min_gap_m:
        return "near_start", f"within {params.min_gap_m * 1e3:.0f} mm of where the pick starts (the item in hand)"
    return None


def _leaves(margin_s: float) -> str:
    return f"will leave the reach {-margin_s:.2f} s before the arm gets there"


# ---------------------------------------------------------------------------------------------------- the shared core
# WHY these are the pre-refactor rank()'s statements, unchanged and in the same order: rank() is held to its old floats bit
# for bit (tests/test_grasp_select.py's golden case), so the scoring is one code path for both entry points.


def _margins(cands: Sequence[GraspCandidate], now_xyz: Sequence[Vector], downstream_axis: Vector, exit_coordinate_m: float | None,
             eta_s: Callable[[int], float]) -> list[float | None]:
    return [_time_margin_s(c, xyz, downstream_axis, exit_coordinate_m, lambda i=i: eta_s(i))
            for i, (c, xyz) in enumerate(zip(cands, now_xyz))]


def _ranked(cands: Sequence[GraspCandidate], now_xyz: Sequence[Vector], margins: Sequence[float | None],
            reasons: Sequence[str | None], *, now_s: float, tcp_xyz: Vector, class_priority: Mapping[str, float],
            failed: Sequence[FailedAttempt], attempts_by_object: Mapping[str, int], downstream_axis: Vector,
            weights: RankWeights) -> list[tuple[int, float, dict, dict]]:
    """(input index, total, weighted terms, raw terms), rejected last, best first."""
    # Relative terms (fifo, top, travel) normalise over the candidates that survive the filters.
    passing = [i for i, reason in enumerate(reasons) if reason is None] or list(range(len(cands)))
    axis = _unit(downstream_axis)
    downstream = [_dot(xyz, axis) for xyz in now_xyz]
    distances = [_distance(xyz, tcp_xyz) for xyz in now_xyz]
    best_priority = max((p for p in class_priority.values()), default=0.0)

    rows = []
    for index, cand in enumerate(cands):
        raw = {
            "quality": min(max(cand.score, 0.0), 1.0),
            "class_priority": (
                class_priority.get(cand.class_id, 0.0) / best_priority if best_priority > 0.0 else 0.0
            ),
            "fifo": _min_max(downstream[index], [downstream[i] for i in passing]),
            "top": _min_max(cand.height_m, [cands[i].height_m for i in passing]),
            "travel": -_over_max(distances[index], [distances[i] for i in passing]),
            "near_failure": -_near_failure(now_xyz[index], failed, weights.near_failure_sigma_m),
            "same_object": -(1.0 - 0.5 ** attempts_by_object.get(cand.object_id, 0)),
            "staleness": -_staleness(cand, now_s),
            "crowding": -min(cand.neighbours_in_jaws, CROWDING_FULL_COUNT) / CROWDING_FULL_COUNT,
            "time_margin": (
                0.0
                if margins[index] is None
                else min(max(margins[index], 0.0), weights.time_margin_cap_s) / weights.time_margin_cap_s
            ),
        }
        terms = {name: getattr(weights, name) * raw[name] for name in TERMS}
        rows.append((index, sum(terms.values()), terms, raw))

    rows.sort(key=lambda item: (reasons[item[0]] is not None, -item[1], cands[item[0]].object_id, item[0]))
    return rows


def _time_margin_s(cand: GraspCandidate, xyz_now: Vector, downstream_axis: Vector, exit_coordinate_m: float | None,
                   eta: Callable[[], float] | None) -> float | None:
    """Seconds between the arm arriving and the item leaving the reach; None off a belt."""
    if exit_coordinate_m is None:
        return None
    axis = _unit(downstream_axis)
    along = _dot(xyz_now, axis)
    speed = _dot(cand.velocity_xyz, axis)
    if along >= exit_coordinate_m:
        to_exit = -math.inf if speed >= 0.0 else math.inf
    elif speed <= 0.0:
        to_exit = math.inf
    else:
        to_exit = (exit_coordinate_m - along) / speed
    arrive = eta() if eta is not None else 0.0
    return to_exit - arrive


def _position_now(cand: GraspCandidate, now_s: float) -> Vector:
    age = max(now_s - cand.seen_s, 0.0)
    return tuple(p + v * age for p, v in zip(cand.xyz, cand.velocity_xyz))  # type: ignore[return-value]


def _near_failure(xyz: Vector, failed: Sequence[FailedAttempt], sigma_m: float) -> float:
    if not failed or sigma_m <= 0.0:
        return 0.0
    return max(math.exp(-(_distance(xyz, miss.xyz) ** 2) / (2.0 * sigma_m**2)) for miss in failed)


def _staleness(cand: GraspCandidate, now_s: float) -> float:
    age = max(now_s - cand.seen_s, 0.0)
    drift = age * (_norm(cand.velocity_xyz) + STALENESS_FLOOR_SPEED_M_S)
    return min(drift / STALENESS_FULL_DRIFT_M, 1.0)


def _min_max(value: float, population: Sequence[float]) -> float:
    low, high = min(population), max(population)
    return 0.0 if high - low < 1e-12 else min(max((value - low) / (high - low), 0.0), 1.0)


def _over_max(value: float, population: Sequence[float]) -> float:
    high = max(population)
    return 0.0 if high < 1e-12 else min(value / high, 1.0)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _unit(a: Sequence[float]) -> Vector:
    length = _norm(a)
    if length < 1e-12:
        return (1.0, 0.0, 0.0)
    return tuple(x / length for x in a)  # type: ignore[return-value]


__all__ = [
    "FailedAttempt", "GraspCandidate", "GraspScene", "GraspVerdict", "IK_FAILURE_LABELS", "IkFailure", "IkResult", "Kinematics",
    "RankWeights", "RefusedPlan", "RobotState", "SelectParams", "TERMS", "flipped_pose", "grasp_yaw", "select_grasps",
]
