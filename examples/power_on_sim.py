"""PowerOn on the bam_fb_v2 sim twin over a HIDDEN cell: plug it in, and it does what is needed. The sim cell and its proof.

    /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- /home/bam/robot_skills/examples/power_on_sim.sh --seed 7 --out <folder>

Zach, 2026-12-03: "as soon as we plug in the robot, it will basically do the correct behavior, whether that is homing,
recalibrating the conveyor belt, or whatever it needs to do based on what's going on. I'd like to see this all work in
simulation ... the rerun playback of it doing this whole thing, and then the output results" and "The routines just run,
and they output/save their results into the deployment folder".

The tree is robot_skills' tasks/trees/PowerOn.xml (HandlePowerCycle, EnsureHomed, HandEyeCalibration, CalibrateConveyor),
ticked by robot_bt; which routine runs is decided by tasks/power_on.py's rules, which its leaves call. State in and out is
a DEPLOYMENT FOLDER (<out>/deployment/bam_fb_v2/: homing/, calibration/hand_eye|background|conveyor/, each with
latest.json): before each plug-in the folder is read onto the blackboard (power_on.blackboard_from), after it the results
are written back. Pointed at the real folder with the real cell driver, the same tree runs unchanged.

The scenarios, back to back on one hidden cell (one seed):
  cold            first plug-in: nothing recorded -> home, hand-eye (with its belt touches), background, conveyor
  warm            re-plugged 10 minutes later, the boards kept power -> nothing moves (only the offline conveyor fit)
  rehomed_same    power cycled an hour later; the re-homing lands on the same zero -> home only
  rehomed_moved   power cycled again; J1's reference has moved (a slipped coupling), so the homing reads a different
                  zero -> home, hand-eye + belt touches, background, conveyor

Every routine runs on the existing sim it was proven on; this file only binds them to one robot and one clock:
  homing      sim2real's full-arm homing (routine_check row "park_first+witness+J1 @ READY", the stock MuJoCo plant with
              its hidden encoder offsets) from a start cell drawn per scenario; the joint references it reads are compared
              with the folder's history by robot_diagnostics' homing_repeatability (fail over 0.1 deg)
  hand-eye    the hand-eye box's sim world at 76875dd (hand_eye_calibration_agent tools/hand_eye_subtree_sim.py, read with
              `git archive`, never a worktree): its hidden true camera, the ruler's hidden arm zeros, its true belt
  background  examples/conveyor_cell_sim.py: a ray-cast D435 through its TRUE pose fed to the REAL BackgroundBuilder
  conveyor    examples/conveyor_cell_sim.py: every touch is TouchOffController on the full-arm MuJoCo contact twin over the
              hidden conveyor
A moved J1 reference is the same hidden fact in every world: the homing's J1 reading moves by it; the hand-eye world's
true J1 zero moves by it (World(j1_zero_deg=...)); the conveyor and its camera are expressed in the arm's new believed
frame (rotated about the twin's J1 axis). The hand-eye world and the conveyor world are separate sims with their own base
frames (the box's belt is the real rig's at x -0.49..-0.19 m; the conveyor twin's is at x +0.35 m), so the conveyor's
camera estimate is the conveyor sim's own, not the hand-eye fit's: said in the report.

The proof per routine is against the hidden truth (`prove`): homing zero error per joint (deg; sim2real's homing gate),
the hand-eye's pick error at the belt pick places (mm; the 1 mm tool gate) and its own gates, the background map
against the true depth, the conveyor fit quantity by quantity (tests/test_calibrate_conveyor_sim.py's limits).

Writes <out>/deployment/bam_fb_v2/ (the folder), <out>/truth/ (sim only, never read by the tree), <out>/scenarios/<name>/
(tick.json: every leaf transition; plan.json: power_on_plan's answer for the same records; events.json: what the rrd and
the report draw) and <out>/summary.json.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tests"))
import conveyor_cell_sim as conveyor  # noqa: E402

DEG = math.pi / 180
EPOCH_S = conveyor.EPOCH_UTC.timestamp()            # the sim clock's zero: 2026-12-02 12:00Z (the conveyor cell's)
ROBOT = "bam_fb_v2"
HOMING_ROW = "park_first+witness+J1 @ READY"        # sim2real's stock full-arm homing, J1 to its top stop included
HAND_EYE_BOX = Path.home() / "hand_eye_calibration_agent"
HAND_EYE_PIN = "76875dd7fe07ee91aad8412f993ec26445044578"   # origin/main: the HandEyeCalibration subtree's sim world (Dec 2)
CACHE = Path.home() / ".cache" / "power-on-sim"
J1_AXIS_POINT_M = np.array([0.019, 0.0, 0.615])     # revolute_3 in the twin's world (sim2real fullarm_plant, measured)
J1_AXIS = np.array([1.0, 0.0, 0.0])
# the gates, each from where it already lives (none invented here)
TOOL_GATE_MM = 1.0                                  # Zach 2026-11-11: "we certainly need final tool error sub 1mm"
BACKGROUND_MIN_COVERAGE = 0.95                      # bam_belt_background BuilderConfig.min_coverage
BACKGROUND_TOL_MM = 6.0                             # BuilderConfig.belt_tol_m: the builder's belt cluster


# =============================================================================================================== the truth

@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    after_s: float              # time since the previous scenario ended
    power_cycle: bool           # the boards rebooted (a new boot identity)
    j1_reference_moved: bool    # J1's reference has moved since the earlier homings (a slipped coupling)
    expect: tuple               # the routines that must run (power_on.ROUTINES' names)


SCENARIOS = (
    Scenario("cold", "Cold plug-in: nothing calibrated", 0.0, True, False,
             ("home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit")),
    Scenario("warm", "Re-plug, everything fresh", 600.0, False, False, ("conveyor_fit",)),
    Scenario("rehomed_same", "Power cycle, the homing repeats", 3600.0, True, False, ("home", "conveyor_fit")),
    Scenario("rehomed_moved", "Power cycle, the homing moved", 3600.0, True, True,
             ("home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit")),
)


@dataclass(frozen=True)
class HiddenCell:
    """What the tree is never told: where the arm lies at each power-on, how far J1's reference moves, the hidden
    conveyor (conveyor_cell_sim.draw_world) and the hand-eye world's seed (its true camera, the arm's true zeros)."""

    seed: int
    homing_start_cell: Mapping[str, int]
    j1_reference_shift_deg: float
    conveyor: Any
    # the five-bar drives' power-up encoder offsets (deg, J1/J2/C1); None keeps sim2real's fixed FIVEBAR_HIDDEN_RAD.
    # WHY optional (setup-routines-sim, 2026-12-06): a seed that draws them proves the homing assumes no offset value
    fivebar_offsets_deg: Mapping[str, float] | None = None

    def to_dict(self) -> dict:
        return {"seed": self.seed, "homing_start_cell": dict(self.homing_start_cell),
                "j1_reference_shift_deg": self.j1_reference_shift_deg,
                "fivebar_offsets_deg": None if self.fivebar_offsets_deg is None else dict(self.fivebar_offsets_deg),
                "conveyor_params": self.conveyor.params,
                "camera_error": self.conveyor.camera_error, "hand_eye_error": self.conveyor.hand_eye_error}


def draw_cell(seed: int, fivebar_offsets_deg: Mapping[str, float] | None = None, homing_start: str = "drawn") -> HiddenCell:
    """`homing_start` "drawn" (default): each power cycle's start cell drawn from the ruler's READY family; "calibration":
    every homing starts from routine_check.CALIBRATION_START (power lost at READY, claw plumb; cell -1). WHY the second
    (setup-routines-sim, 2026-12-06): the stock row homes 51.5 % of the drawn starts (sim2real data/homing_routine_2026-11-13
    card, 12 trips), so a seed can test the start's luck instead of the offsets; the draws below stay in the same order."""
    from sim2real.sim.homing import routine_ruler as ruler

    rng = np.random.default_rng([seed, 2026_12_03])
    ready = [i for i, c in enumerate(ruler.grid_cells()) if c["family"] == next(iter(ruler.FIVEBAR_LEVELS))]
    starts = {s.name: int(rng.choice(ready)) for s in SCENARIOS if s.power_cycle}
    # WHY 0.4-0.8 deg: well over the repeatability gate's 0.1 deg fail (a real slip, not noise), and small enough that
    # the arm still reaches every planned stop and touch in its new frame
    shift = float(rng.uniform(0.4, 0.8) * rng.choice([-1.0, 1.0]))
    if homing_start == "calibration":
        starts = dict.fromkeys(starts, -1)
    elif homing_start != "drawn":
        raise ValueError(f"homing_start: 'drawn' or 'calibration', not {homing_start!r}")
    return HiddenCell(seed, starts, shift, conveyor.draw_world(seed), fivebar_offsets_deg)


def _rotation_about(axis, angle_rad) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(axis, float) * angle_rad).as_matrix()


def _rpy_of(R) -> tuple[float, float, float]:
    """(roll, pitch, yaw) with R = Rz(yaw) Ry(pitch) Rx(roll) (conveyor_cell_sim._rot's convention)."""
    return (math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1.0, min(1.0, R[2, 0]))), math.atan2(R[1, 0], R[0, 0]))


def seen_by_shifted_arm(world, j1_shift_deg: float):
    """The hidden conveyor and its camera as the arm sees them once J1's zero is off by `j1_shift_deg`: everything fixed in
    the cell turns by -shift about the twin's J1 axis in the arm's believed frame. Re-expressed in conveyor_model's
    parameters (pose -> height, tilts, yaw; the slide along travel -> the sag's phase; across -> the rail faces) and
    checked against the rotated true surface (under 0.02 mm, else it raises)."""
    if not j1_shift_deg:
        return world
    from sim2real.fit.conveyor_model import ConveyorModel

    G = _rotation_about(J1_AXIS, -j1_shift_deg * DEG)

    def moved(p):
        return (np.asarray(p, float) - J1_AXIS_POINT_M) @ G.T + J1_AXIS_POINT_M

    truth = world.model()
    n = truth.nominal
    R = G @ truth.rotation()
    origin = moved(truth.origin())
    u_axis, v_axis = R[:, 0], R[:, 1]
    ref = np.asarray(n.ref_xyz_m, float)
    du, dv = np.linalg.solve(np.column_stack([u_axis[:2], v_axis[:2]]), ref[:2] - origin[:2])
    origin = origin + du * u_axis + dv * v_axis
    roll, pitch, yaw = _rpy_of(R)
    phase = 2 * math.pi * du / n.idler_pitch_m
    c, s = world.params["sag_cos_m"], world.params["sag_sin_m"]
    params = {**world.params, "height_m": float(origin[2] - ref[2]), "roll_rad": roll, "pitch_rad": pitch,
              "yaw_rad": yaw - n.travel_yaw_rad,
              "sag_cos_m": c * math.cos(phase) + s * math.sin(phase), "sag_sin_m": -c * math.sin(phase) + s * math.cos(phase),
              "left_face_v_m": world.params["left_face_v_m"] - dv, "right_face_v_m": world.params["right_face_v_m"] - dv}
    shifted = ConveyorModel(n, **params)
    grid = moved(truth.surface_grid(15, 11).reshape(-1, 3))
    miss = float(np.max(np.abs(shifted.surface_z(grid[:, 0], grid[:, 1]) - grid[:, 2])))
    if miss > 2e-5:
        raise ValueError(f"the shifted conveyor misses the rotated truth by {miss * 1e3:.3f} mm")
    camera = conveyor.SimCamera(world)
    T_true = camera.T_true.copy()
    T_true[:3, :3] = G @ T_true[:3, :3]
    T_true[:3, 3] = moved(T_true[:3, 3])
    R_err = camera.T_cad[:3, :3].T @ T_true[:3, :3]
    camera_error = {"xyz_m": tuple(float(v) for v in T_true[:3, 3] - camera.T_cad[:3, 3]), "rpy_rad": _rpy_of(R_err)}
    return replace(world, params={k: float(v) for k, v in params.items()}, camera_error=camera_error)


@contextlib.contextmanager
def hidden_fivebar_offsets(offsets_deg: Mapping[str, float] | None):
    """sim2real's full-arm plant with these five-bar power-up offsets (its module constant FIVEBAR_HIDDEN_RAD, read only by
    the plant's reset: the truth side, never a procedure), restored after; yields the offsets in force (deg, by role)."""
    from sim2real.sim.homing import fullarm_plant as plant

    roles = {"revolute_3": "J1", "revolute_6": "J2", "revolute_7": "C1"}
    before = dict(plant.FIVEBAR_HIDDEN_RAD)
    if offsets_deg is not None:
        by_role = {role: joint for joint, role in roles.items()}
        plant.FIVEBAR_HIDDEN_RAD = {**before, **{by_role[r]: math.radians(float(v)) for r, v in offsets_deg.items()}}
    try:
        yield {roles.get(j, j): math.degrees(v) for j, v in plant.FIVEBAR_HIDDEN_RAD.items()}
    finally:
        plant.FIVEBAR_HIDDEN_RAD = before


# =============================================================================================================== the worlds

def drop_non_finite_markers(frame, *, tag=None, log=None):
    """Mark each 'used' marker whose pixels are not all finite as 'not_finite' (so no FiducialDetection is built from it: that
    stop reads 'marker not seen'), appending {tag, id, why} to `log`. Returns the frame.

    WHY (homing-fixes round 3, 2026-12-10): the unseen seed 31 aborted CollectHandEye's whole stop run at step 69 - the hand-eye
    box's sim camera handed marker #20's non-finite pixels to FiducialDetection, which refuses them, and run_hw_sequence aborts on
    the first failing step. A real detector that loses a marker skips that view; one bad capture must cost one stop, not the run
    (if too few stops then see it, the hand-eye fit refuses by name)."""
    for marker in getattr(frame, "markers", None) or ():
        if marker.get("state") == "used" and not np.all(np.isfinite(np.asarray(marker.get("pixels"), float))):
            marker["state"] = "not_finite"
            if log is not None:
                log.append({"tag": tag, "id": marker.get("id"), "why": "corners not finite"})
    return frame


def guard_box_camera(box, log):
    """Wrap the hand-eye box's SimCamera.capture once with drop_non_finite_markers (the box is pinned at HAND_EYE_PIN, so the
    guard lives here, on the sim side, never in its archive)."""
    camera = box.BH.SimCamera
    if getattr(camera.capture, "_finite_guard", False):
        return
    capture = camera.capture

    def guarded(self, *args, **kwargs):
        return drop_non_finite_markers(capture(self, *args, **kwargs), tag=getattr(self, "_tag", None), log=log)

    guarded._finite_guard = True
    camera.capture = guarded


BAD_CAPTURES: list = []          # every capture guard_box_camera turned into 'marker not seen', for the run's summary


def hand_eye_box():
    """The hand-eye box's sim world at HAND_EYE_PIN (extracted once with `git archive`), running THIS checkout's leaves."""
    root = CACHE / f"hand_eye_calibration_agent-{HAND_EYE_PIN[:7]}"
    if not (root / "tools" / "hand_eye_subtree_sim.py").exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(HAND_EYE_BOX), "archive", HAND_EYE_PIN], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
    # WHY the override: the box pins robot_skills at its own sha; PowerOn must run the leaves of the tree it ticks
    os.environ["ROBOT_SKILLS_SRC"] = str(REPO / "src")
    os.environ.setdefault("ROBOT_BT_SRC", str(Path.home() / "robot_behaviour_tree" / "src"))
    if str(root / "tools") not in sys.path:
        sys.path.insert(0, str(root / "tools"))
    import hand_eye_subtree_run as run_tools
    import hand_eye_subtree_sim as sim

    guard_box_camera(sim, BAD_CAPTURES)
    return sim, run_tools


class ConveyorInTheCell(conveyor.SimConveyorCell):
    """conveyor_cell_sim's cell on the power-on cell's clock and stamps, writing into the deployment folder:
    calibration/background/ (the builder's maps), calibration/conveyor/ (touch sets, touch runs, a record per fit)."""

    def __init__(self, owner: PowerOnSimCell, world, workers: int):
        self.owner = owner
        super().__init__(world.seed, workdir=owner.folder / "calibration", record_dir=owner.folder / "calibration" / "conveyor",
                         workers=workers)
        self.world = world
        self.camera = conveyor.SimCamera(world)
        self._requests = None

    # the stamps the captures hold on are the power-on cell's (its zero generation, its installed camera pose)
    homed_stamp = property(lambda self: self.owner.calibration_context()["homed"], lambda self, value: None)
    hand_eye_stamp = property(lambda self: self.owner.calibration_context()["hand_eye"], lambda self, value: None)

    def clock_s(self) -> float:
        return self.owner.t - EPOCH_S

    def now_utc(self) -> str:
        from robot_skills.tasks.power_on import utc_of_s

        return utc_of_s(self.owner.t)

    def background_requests(self):
        self._requests = super().background_requests()
        return self._requests

    def newest_background(self):
        if self._requests is not None:              # the capture took the builder's stream time
            self.owner.t += self._requests.t
            self.owner.event("background", frames_s=self._requests.t)
            self._requests = None
        return super().newest_background()

    def run_touch_off(self, spec):
        # WHY swap the folder: the parent writes its touch-run log beside its work files; here that is calibration/conveyor
        work, self.dir = self.dir, self.owner.folder / "calibration" / "conveyor"
        self.dir.mkdir(parents=True, exist_ok=True)
        start = len(self.touch_runs)
        try:
            calls, runs = super().run_touch_off(spec)
        finally:
            self.dir = work
        flown = self.touch_runs[start:]
        arm = conveyor.FivebarNominal(conveyor.HOME)
        for touch in flown:
            self.owner.t += float(touch["sim_s"]) + 4.0     # each touch's own time on the twin, and the move to its start
            call = touch["call"] or {}
            q = call.get("contact_q_rad")
            links = None
            if isinstance(q, Mapping) and all(j in q for j in conveyor.JOINTS):
                links = arm.link_poses(q)
            contact = None
            if call.get("contact_s_m") is not None:
                contact = (np.asarray(call["start_xyz_m"]) + np.asarray(call["direction"]) * float(call["contact_s_m"])).tolist()
            self.owner.event("conveyor_touch", name=touch["name"], surface=call.get("surface"), contact_m=contact,
                             q=q, links=links, sim_s=touch["sim_s"], first_contact=touch.get("truth_first_contact"))
        return calls, runs

    def keep_touch_set(self, document) -> Path:
        path = self.owner.folder / "calibration" / "conveyor" / "touch_sets" / f"touch_set_{self.now_utc().replace(':', '')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, default=float) + "\n")
        return path

    def fit_conveyor(self, **captures):
        self.record_dir = self.owner.folder / "calibration" / "conveyor" / f"record_{self.now_utc().replace(':', '')}"
        result = super().fit_conveyor(**captures)
        self.owner.last_conveyor = result         # the proof scores it against the world it was fitted in
        self.owner.event("conveyor_fit", record=str(result.record))
        return result


# =============================================================================================================== the cell

class PowerOnSimCell:
    """The robot PowerOn.xml's leaves call, in sim: the boards, the homing, the hand-eye world's driver, the conveyor cell.
    One clock (`t`, unix s) for all of them."""

    name = "bam_fb_v2 twin, hidden cell"

    def __init__(self, hidden: HiddenCell, folder: Path, *, workers: int = 4) -> None:
        self.hidden, self.folder, self.workers = hidden, Path(folder), workers
        self.folder.mkdir(parents=True, exist_ok=True)
        self.t = EPOCH_S
        self.boot_id: str | None = None
        self.boots = 0
        self.scenario: Scenario | None = None
        self.j1_shift_deg = 0.0
        self.zero_generation: int | None = None
        self.camera_generation: str | None = None
        self.events: list[dict] = []
        self.homings: list[dict] = []
        self.hand_eye_driver = None
        self.hand_eye_world = None
        self.conveyor = None
        self.records = None
        self.last_conveyor = None

    # ---- the scenario ------------------------------------------------------------------------------------------------
    def plug_in(self, scenario: Scenario, records) -> None:
        """Power arrives: time has passed, the boards booted (or kept power), J1's reference may have moved."""
        self.scenario, self.records = scenario, records
        self.t += scenario.after_s
        if scenario.power_cycle or self.boot_id is None:
            self.boots += 1
            self.boot_id = f"boot-{self.boots}"
        if scenario.j1_reference_moved:
            self.j1_shift_deg = self.hidden.j1_reference_shift_deg
        homing = records.homing or {}
        self.zero_generation = homing.get("zero_generation")
        check = (records.hand_eye or {}).get("check") or {}
        self.camera_generation = (f"cam-{int(check['camera_pose_stamp'])}" if check.get("camera_pose_stamp") else None)
        sim, _ = hand_eye_box()
        base_j1 = float(np.degrees(sim.World(name="power_on", seed=self.hidden.seed).tr["zeros"][0]))
        self.hand_eye_world = sim.World(name="power_on", seed=self.hidden.seed, j1_zero_deg=base_j1 + self.j1_shift_deg)
        q0 = None if self.hand_eye_driver is None else self.hand_eye_driver.q
        self.hand_eye_driver = sim.SimDriver(self.hand_eye_world, self.folder / "calibration" / "hand_eye" / "runs" / scenario.name,
                                             start_s=self.t, q0=q0)
        world = seen_by_shifted_arm(self.hidden.conveyor, self.j1_shift_deg)
        self.conveyor = ConveyorInTheCell(self, world, self.workers)
        self.events = []
        self.event("plug_in", scenario=scenario.name, boot_id=self.boot_id, j1_shift_deg=self.j1_shift_deg)

    def event(self, kind: str, **data) -> None:
        self.events.append({"t": self.t, "kind": kind, **data})

    def clock_s(self) -> float:
        return self.t

    # ---- boards and homing (HandlePowerCycle, EnsureHomed) -------------------------------------------------------------
    def board_boot_verdict(self) -> str:
        from robot_skills.tasks.power_on import board_boot_verdict

        return board_boot_verdict(replace(self.records, boot_id_now=self.boot_id))

    def home(self) -> bool:
        """sim2real's full-arm homing episode from where the arm lay at power-on (MuJoCo, its hidden encoder offsets)."""
        from sim2real.sim.homing import routine_check as rc
        from sim2real.sim.homing import routine_media as media
        from sim2real.sim.homing.fullarm_plant import FullArmHomingPlant

        cell = self.hidden.homing_start_cell[self.scenario.name]
        wall = time.time()
        with hidden_fivebar_offsets(self.hidden.fivebar_offsets_deg) as offsets_deg:
            report, _ = media.traced(HOMING_ROW, "nominal", cell, every=10)
        model = FullArmHomingPlant(**rc.plant_kwargs("nominal"), **rc.j1_plant([HOMING_ROW])).rig.model
        trace = report.pop("trace") or {}
        sticks = media.stick(model, trace.get("qpos") or [])
        homed = report.get("outcome_class") == "homed"
        roles = {"revolute_3": "J1", "revolute_6": "J2", "revolute_7": "C1", "revolute_11": "W1", "revolute_14": "W2",
                 "revolute_17": "W3", "revolute_5": "CLAW"}
        reading = {}
        for stall in report.get("stalls") or []:
            reading[roles.get(stall["joint"], stall["joint"])] = float(stall["link_deg"])
        if "J1" in reading:                         # the moved reference: the homing reads it where it now is
            reading["J1"] += self.j1_shift_deg
        start_t = self.t
        self.t += float(report.get("time_s") or 0.0)
        self.homings.append({"scenario": self.scenario.name, "cell": cell, "start": report.get("start"), "homed": homed,
                             "outcome": report.get("outcome_class"), "zero_error_deg": report.get("zero_error_deg"),
                             "reference_deg": reading, "time_s": report.get("time_s"), "wall_s": time.time() - wall,
                             "j1_shift_deg": self.j1_shift_deg, "stamp_s": self.t, "fivebar_hidden_offset_deg": offsets_deg})
        self.event("homing", t0=start_t, start=report.get("start"), outcome=report.get("outcome_class"),
                   trace={"t": trace.get("t"), "step": trace.get("step"), "link_deg": trace.get("link_deg"), "sticks": sticks,
                          "qpos": trace.get("qpos")})
        return homed

    def homing_repeat_verdict(self) -> str:
        """robot_diagnostics' homing_repeatability: this homing's references against the folder's history."""
        from robot_diagnostics.stock.homing import HomingRepeatabilityConfig, HomingStamp, homing_repeatability
        from robot_skills.tasks.power_on import next_zero_generation

        history_path = self.folder / "homing" / "history.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        last = self.homings[-1]
        now = HomingStamp(robot=ROBOT, stamp_s=last["stamp_s"], zero_rad={j: v * DEG for j, v in last["reference_deg"].items()},
                          homed=last["homed"], method=HOMING_ROW, boot=dict.fromkeys(last["reference_deg"], self.boot_id),
                          detail=f"sim start cell {last['cell']}")
        verdict = homing_repeatability(HomingRepeatabilityConfig(), (history, now))
        last["repeat"] = {"verdict": verdict.verdict, "value_deg": verdict.value, "message": verdict.message}
        self.zero_generation = next_zero_generation(self.zero_generation, verdict.verdict)
        last["zero_generation"] = self.zero_generation
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps([*history, now.to_dict()], indent=1) + "\n")
        self.event("homing_verdict", verdict=verdict.verdict, value_deg=verdict.value, zero_generation=self.zero_generation)
        return verdict.verdict

    # ---- the hand-eye (HandEyeCalibration) -----------------------------------------------------------------------------
    @property
    def robot_copy(self):
        return self.hand_eye_driver.robot_copy

    def _on_hand_eye(self, call, *args):
        driver = self.hand_eye_driver
        driver.t = self.t
        out = call(*args)
        self.t = driver.t
        return out

    def run(self, plan):
        t0 = self.t
        recording = self._on_hand_eye(self.hand_eye_driver.run, plan)
        stops = []
        for tag, capture in recording.captures.items():
            frame = capture.frame
            q = getattr(frame, "q_read", None)
            if q is None:
                continue
            seen = [m for m in getattr(frame, "markers", []) if m.get("id") == 20 and m.get("state") == "used"]
            stops.append({"tag": tag, "q": [float(v) for v in q], "seen": bool(seen),
                          "t": float(getattr(capture, "stamp", 0.0) or 0.0)})
        self.event("hand_eye_stops", t0=t0, name=plan.name, captures=len(recording.captures), status=recording.status,
                   stops=stops)
        return recording

    def touch_off(self, spec):
        felt = self._on_hand_eye(self.hand_eye_driver.touch_off, spec)
        self.event("hand_eye_belt_touches", felt=felt)
        return felt

    def save_hand_eye(self, report: dict) -> None:
        self.hand_eye_driver.save_hand_eye(report)
        if report.get("passed"):
            self.camera_generation = f"cam-{int(report['camera_pose']['header']['stamp'])}"
        self.event("hand_eye_report", passed=report.get("passed"), reasons=report.get("reasons"))

    # ---- the conveyor (CalibrateConveyor) -------------------------------------------------------------------------------
    def calibration_context(self) -> dict:
        from robot_skills.tasks.power_on import utc_of_s, zero_generation_id

        return {"now_utc": utc_of_s(self.t), "homed": zero_generation_id(self.zero_generation), "hand_eye": self.camera_generation}

    @property
    def joint_names(self):
        return self.conveyor.joint_names

    def __getattr__(self, name):
        # the conveyor leaves' calls (background_requests, newest_background, charuco_cameras, run_charuco_sweep,
        # conveyor_nominal, touch_reach, touch_layout, touch_settings, run_touch_off, keep_touch_set, fit_conveyor)
        if name in CONVEYOR_CALLS and self.__dict__.get("conveyor") is not None:
            return getattr(self.__dict__["conveyor"], name)
        raise AttributeError(name)


CONVEYOR_CALLS = ("background_requests", "newest_background", "charuco_cameras", "run_charuco_sweep", "conveyor_nominal",
                  "touch_reach", "touch_layout", "touch_settings", "run_touch_off", "keep_touch_set", "fit_conveyor")


# =============================================================================================================== the folder

class DeploymentFolder:
    """<out>/deployment/bam_fb_v2/: the records PowerOn starts from and writes back (tasks/power_on.PriorRecords).

    homing/latest.json                 bam-homing/1: the last homing's boot, zero generation and when it began
    homing/history.json                every homing's references (robot_diagnostics HomingStamp), the repeatability baseline
    calibration/hand_eye/latest.json   bam-camera-pose/1: T_base_camera, the PoseStamped, its passed check
    calibration/hand_eye/belt_touches.json, runs/<scenario>/report.json (the HandEyeReport)
    calibration/background/latest.json the capture (valid on the installed camera pose); v*.npz: the builder's maps
    calibration/conveyor/latest.json   the touch set's capture and the newest fit's record (bam-calibration-evidence/1)
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _read(self, rel: str):
        p = self.path / rel
        return json.loads(p.read_text()) if p.exists() else None

    def records(self, boot_id_now: str | None):
        from robot_skills.tasks.power_on import PriorRecords

        homing = self._read("homing/latest.json")
        hand_eye = self._read("calibration/hand_eye/latest.json")
        background = self._read("calibration/background/latest.json")
        conveyor_doc = self._read("calibration/conveyor/latest.json") or {}
        return PriorRecords(boot_id_now=boot_id_now,
                            homing=None if homing is None else {k: homing[k] for k in ("boot_id", "zero_generation", "zero_since_s")},
                            hand_eye=None if hand_eye is None else {"camera_pose": hand_eye["camera_pose"], "check": hand_eye["check"]},
                            belt_touches=self._read("calibration/hand_eye/belt_touches.json"),
                            background=None if background is None else background["capture"],
                            touch_set=conveyor_doc.get("touch_set"))

    def write(self, records, cell: PowerOnSimCell, conveyor_result) -> list[str]:
        """The tick's records back into the folder; returns the files written."""
        from robot_msgs.geometry import PoseStamped

        written = []

        def put(rel, doc):
            p = self.path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(doc, indent=1, default=float) + "\n")
            written.append(rel)

        if records.homing:
            last = cell.homings[-1] if cell.homings else {}
            put("homing/latest.json", {"schema": "bam-homing/1", "robot": ROBOT, **records.homing,
                                       "stamp_s": last.get("stamp_s"), "method": HOMING_ROW,
                                       "reference_deg": last.get("reference_deg"), "repeat": last.get("repeat")})
        if records.hand_eye:
            pose = records.hand_eye["camera_pose"]
            T = np.asarray(PoseStamped.from_dict(pose).pose.to_matrix(), float)
            put("calibration/hand_eye/latest.json", {"schema": "bam-camera-pose/1", "frame": "base_link",
                                                     "convention": "p_base = T_base_camera @ p_camera_optical",
                                                     "stamp_utc": _utc(pose["header"]["stamp"]), "T_base_camera": T.tolist(),
                                                     "camera_pose": pose, "check": records.hand_eye["check"],
                                                     "world": "the hand-eye box's sim world (its base frame)"})
        if records.belt_touches:
            put("calibration/hand_eye/belt_touches.json", records.belt_touches)
        if records.background:
            put("calibration/background/latest.json", {"schema": "bam-background-capture/1", "capture": records.background})
        if records.touch_set or conveyor_result is not None:
            put("calibration/conveyor/latest.json", {
                "schema": "bam-conveyor-calibration/1", "touch_set": records.touch_set,
                "record": None if conveyor_result is None else str(conveyor_result.record),
                "joint_space": None if conveyor_result is None else str(conveyor_result.joint_space),
                "detail": None if conveyor_result is None else conveyor_result.detail})
        return written


def _utc(stamp_s) -> str:
    return dt.datetime.fromtimestamp(float(stamp_s), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================================================== one plug-in

def plug_in(cell: PowerOnSimCell, folder: DeploymentFolder, scenario: Scenario, out: Path) -> dict:
    """Read the folder, tick PowerOn to completion, write the folder back; the scenario's tick log, plan and events."""
    from robot_behaviour_tree.engine import Simulator
    from robot_behaviour_tree.repo import Repo
    from robot_skills.skills.calibrate.conveyor_calibration import ConveyorCalibration
    from robot_skills.tasks.power_on import ACTION_OF, ROUTINES, blackboard_from, power_on_plan, records_from

    boot_before = cell.boot_id
    records = folder.records(None)
    cell.plug_in(scenario, records)
    records = replace(records, boot_id_now=cell.boot_id)
    started = cell.t
    wall = time.time()
    sim = Simulator(Repo.load(REPO / "src" / "robot_skills"), "PowerOn", blackboard_from(records), robot=cell)
    result = sim.run()
    board = dict(sim.blackboard)
    after = records_from(board, cell.boot_id)
    conveyor_result = board.get("conveyor")
    if conveyor_result is not None and not isinstance(conveyor_result, ConveyorCalibration):
        conveyor_result = ConveyorCalibration.from_dict(conveyor_result)
    written = folder.write(after, cell, conveyor_result)
    by_action = {a: r for r, a in ACTION_OF.items()}
    leaf_rows = [r for r in sim.rows if r.get("kind") in ("action", "condition") and r.get("status") in ("SUCCESS", "FAILURE")]
    ran = [by_action[r["node"]] for r in leaf_rows if r["kind"] == "action" and r["status"] == "SUCCESS" and r["node"] in by_action]
    ran = tuple(r for r in ROUTINES if r in ran)
    # the callable on the same records, with the zero generation the homing ended on: it must agree with the tree
    plan = power_on_plan(records, homing_generation=cell.zero_generation,
                         calibration_generation=(f"cam-{int(records.hand_eye['check']['camera_pose_stamp'])}"
                                                 if records.hand_eye else None), now_s=started)
    folder_dir = out / "scenarios" / scenario.name
    folder_dir.mkdir(parents=True, exist_ok=True)
    why = {k: str(board.get(k) or "") for k in ("hand_eye_why", "background_why", "charuco_why", "touch_why", "homing_repeat",
                                                 "board_boot", "last_error")}
    tick = [{"t_s": r["t_s"] - started, "node": r["node"], "kind": r["kind"], "status": r["status"], "path": r["path"]}
            for r in leaf_rows]
    (folder_dir / "tick.json").write_text(json.dumps({"scenario": scenario.name, "rows": tick, "why": why}, indent=1) + "\n")
    (folder_dir / "plan.json").write_text(json.dumps(plan.to_dict(), indent=1) + "\n")
    (folder_dir / "events.json").write_text(json.dumps({"scenario": scenario.name, "t0": started, "events": cell.events,
                                                       "tree_rows": [{**r, "t_s": r["t_s"] - started} for r in sim.rows
                                                                     if r.get("kind") in ("action", "condition")]},
                                                      default=_plain) + "\n")
    return {"scenario": scenario.name, "title": scenario.title, "result": result, "ran": list(ran), "expected": list(scenario.expect),
            "plan_runs": list(plan.runs), "plan_why": dict(plan.why), "agrees": list(ran) == list(plan.runs) == list(scenario.expect),
            "boot": {"before": boot_before, "now": cell.boot_id}, "why": why, "sim_s": cell.t - started, "wall_s": time.time() - wall,
            "zero_generation": cell.zero_generation, "camera_generation": cell.camera_generation, "written": written,
            "arm_moved": any(e["kind"] in ("homing", "hand_eye_stops", "hand_eye_belt_touches", "conveyor_touch") for e in cell.events),
            "camera_captured": any(e["kind"] in ("background", "hand_eye_stops") for e in cell.events),
            "conveyor_record": None if conveyor_result is None else str(conveyor_result.record),
            "last_error": str(board.get("last_error") or "")}


def _plain(value):
    for attr in ("to_dict", "tolist"):
        f = getattr(value, attr, None)
        if callable(f):
            return f()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


# =============================================================================================================== the proof

def prove(cell: PowerOnSimCell, row: dict, out: Path) -> dict:
    """Each routine that ran in this plug-in against the hidden truth."""
    from sim2real.sim.homing import routine_ruler as ruler

    proof: dict[str, Any] = {}
    name = row["scenario"]
    homing = next((h for h in cell.homings if h["scenario"] == name), None)
    if homing is not None:
        errors = {j: v for j, v in (homing["zero_error_deg"] or {}).items() if v is not None}
        worst = max(abs(v) for v in errors.values()) if errors else None
        proof["homing"] = {"outcome": homing["outcome"], "start": homing["start"], "zero_error_deg": errors, "worst_deg": worst,
                           "gate_deg": ruler.GATE_DEG, "passed": homing["homed"] and worst is not None and worst <= ruler.GATE_DEG,
                           "repeat": homing.get("repeat"), "j1_reference_shift_deg": homing["j1_shift_deg"],
                           "zero_generation": homing.get("zero_generation"), "time_s": homing["time_s"], "wall_s": homing["wall_s"],
                           "fivebar_hidden_offset_deg": homing.get("fivebar_hidden_offset_deg")}
    driver = cell.hand_eye_driver
    if "hand_eye" in row["ran"] and driver.saved:
        _, run_tools = hand_eye_box()
        report = driver.saved[-1]
        cam = run_tools.camera_matrix(report["camera_pose"])
        world = cell.hand_eye_world
        picks = pick_errors(world, cam)
        R_err = cam[:3, :3].T @ world.true_camera[:3, :3]
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_err) - 1) / 2))))
        left = [s["left_out_mm"] for s in report["stops"] if s.get("left_out_mm") is not None]
        proof["hand_eye"] = {
            "passed_own_gates": bool(report["passed"]), "reasons": report["reasons"], "gates": report.get("gates"),
            "stops": len(report["stops"]), "seen": sum(bool(s["seen"]) for s in report["stops"]),
            "left_out_p95_mm": float(np.percentile(left, 95)) if left else None,
            "belt_felt_minus_seen_mm": [p["felt_minus_seen_mm"] for p in (report.get("belt") or {}).get("points", [])],
            "camera_position_error_mm": float(np.linalg.norm(cam[:3, 3] - world.true_camera[:3, 3]) * 1e3),
            "camera_rotation_error_deg": angle,
            "pick_error_at_belt_mm": picks["pick"], "camera_error_at_belt_mm": picks["camera"], "arm_error_at_belt_mm": picks["arm"],
            "gate_mm": TOOL_GATE_MM, "passed": bool(report["passed"]) and picks["pick"]["worst"] <= TOOL_GATE_MM,
            "world": world.describe(), "camera_true": world.true_camera.tolist(), "camera_fit": cam.tolist()}
        # the run in the box's own run schema (hand-eye-bamfb-run/1), so its viser viewer (tools/hand_eye_viser.py) opens it
        try:
            record = run_tools.run_json(world, driver, report, f"power-on-{name}", f"PowerOn sim: {row['title']}",
                                        "HandEyeCalibration inside PowerOn (robot_skills examples/power_on_sim.py)")
            run_dir = cell.folder / "calibration" / "hand_eye" / "runs" / name
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "run.json").write_text(json.dumps(record, separators=(",", ":"), default=_plain) + "\n")
            proof["hand_eye"]["viewer_run"] = str(run_dir)
        except Exception as error:  # noqa: BLE001 - the viewer's file is a convenience; the proof stands without it
            proof["hand_eye"]["viewer_run_error"] = f"{type(error).__name__}: {error}"
        previous = getattr(cell, "_previous_camera", None)
        if previous is not None:      # the pose the folder held before: the pick error it would give on today's arm
            proof["hand_eye"]["previous_pose_pick_error_mm"] = pick_errors(world, previous)["pick"]
        cell._previous_camera = cam
    if "background" in row["ran"]:
        proof["background"] = prove_background(cell)
    if "conveyor_touch" in row["ran"] and row.get("conveyor_record"):
        proof["conveyor"] = prove_conveyor(cell, row)
    return proof


def pick_errors(world, camera) -> dict:
    """At the box's 48 belt pick places (hand_eye_subtree_run.belt_places): where `camera` sees the claw tip minus where the
    arm's own model puts it (belt_hover_sim.grade's pick_mm: the error a camera-guided pick meets), and its two parts,
    the camera's (vs the true camera) and the arm's (true vs model: the hidden zeros, a moved J1 included). WHY the pick
    error is the gate: once J1's zero moved, a correct fit is NOT the true camera; it is the camera in the arm's new
    frame, which cancels the arm's error (Zach's tool gate is about where the tool lands, 1 mm)."""
    sim, run_tools = hand_eye_box()
    import belt_hover_sim

    rows = belt_hover_sim.grade(world.tr, {"T_base_camera": np.asarray(camera, float), "zeros": np.zeros(6)},
                                run_tools.belt_places(world.tr))

    def stats(key):
        v = np.array([r[key] for r in rows])
        return {"worst": float(v.max()), "rms": float(np.sqrt(np.mean(v ** 2))), "places": len(v)}

    return {"pick": stats("pick_mm"), "camera": stats("camera_mm"), "arm": stats("arm_mm")}


def prove_background(cell: PowerOnSimCell) -> dict:
    from bam_belt_background.store import BackgroundStore

    store = BackgroundStore(cell.folder / "calibration" / "background")
    m = store.load(store.versions()[-1])
    camera = cell.conveyor.camera
    mask = camera.belt_mask & np.asarray(m.covered, bool) & (np.asarray(m.depth_m) > 0)
    err_mm = (np.asarray(m.depth_m)[mask] - camera.optical_z[mask]) * 1e3
    p95 = float(np.percentile(np.abs(err_mm), 95))
    return {"version": int(m.version), "coverage": float(m.coverage), "median_error_mm": float(np.median(err_mm)),
            "p95_abs_error_mm": p95, "pixels": int(mask.sum()), "min_coverage": BACKGROUND_MIN_COVERAGE,
            "tolerance_mm": BACKGROUND_TOL_MM,
            "note": "the sim camera adds a +1 mm range bias (conveyor_cell_sim SimCamera.frame): the median reads it",
            "passed": float(m.coverage) >= BACKGROUND_MIN_COVERAGE and p95 <= BACKGROUND_TOL_MM}


def prove_conveyor(cell: PowerOnSimCell, row: dict) -> dict:
    """The newest fit against the hidden conveyor as the arm sees it, with test_calibrate_conveyor_sim's limits."""
    import test_calibrate_conveyor_sim as ruler_test

    calibration = cell.last_conveyor
    score = conveyor.score(cell.conveyor.world, calibration)
    judged = ruler_test.judged(score, calibration)
    over = {q: e for q, (e, limit) in judged.items() if e > limit}
    return {"table": score["table"], "hover": {k: v for k, v in score["hover"].items() if k != "rows"},
            "touches": score["touches"], "free": score["free"], "limits": ruler_test.LIMITS, "judged": sorted(judged),
            "hover_p95_limit_mm": ruler_test.HOVER_P95_MM, "over_limit": over, "record": str(calibration.record),
            "passed": not over and score["hover"]["p95_mm"] <= ruler_test.HOVER_P95_MM}


# =============================================================================================================== main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Plug the bam_fb_v2 sim twin in four times; PowerOn decides what runs.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True, help="the run folder (the deployment folder is <out>/deployment/bam_fb_v2)")
    ap.add_argument("--workers", type=int, default=4, help="touch twin processes (each touch is one MuJoCo world)")
    ap.add_argument("--only", nargs="*", default=None, help="run only these scenarios (in order; the folder carries over)")
    ap.add_argument("--fivebar-offsets-deg", nargs="*", default=None, metavar="ROLE=DEG",
                    help="hide these five-bar power-up encoder offsets (J1=.. J2=.. C1=..); default: sim2real's fixed ones")
    ap.add_argument("--homing-start", choices=("drawn", "calibration"), default="drawn",
                    help="drawn: a READY-family start per power cycle (default); calibration: CALIBRATION_START every time")
    a = ap.parse_args(argv)
    offsets = None if a.fivebar_offsets_deg is None else {k: float(v) for k, v in (x.split("=", 1) for x in a.fivebar_offsets_deg)}
    out = Path(a.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    hidden = draw_cell(a.seed, offsets, a.homing_start)
    (out / "truth").mkdir(parents=True)
    (out / "truth" / "hidden_cell.json").write_text(json.dumps(hidden.to_dict(), indent=1, default=float) + "\n")
    folder = DeploymentFolder(out / "deployment" / ROBOT)
    cell = PowerOnSimCell(hidden, folder.path, workers=a.workers)
    rows = []
    for scenario in SCENARIOS:
        if a.only and scenario.name not in a.only:
            continue
        print(f"== {scenario.name}: {scenario.title}", flush=True)
        row = plug_in(cell, folder, scenario, out)
        row["proof"] = prove(cell, row, out)
        rows.append(row)
        print(f"   {row['result']}  ran {row['ran']}  expected {row['expected']}  plan {row['plan_runs']}  "
              f"agrees {row['agrees']}  sim {row['sim_s']:.0f} s  wall {row['wall_s']:.0f} s", flush=True)
        for routine, p in row["proof"].items():
            print(f"   {routine}: passed={p.get('passed')}", flush=True)
        if BAD_CAPTURES:
            print(f"   hand-eye captures with non-finite marker corners (read as not seen): {BAD_CAPTURES}", flush=True)
        (out / "summary.json").write_text(json.dumps({"seed": a.seed, "hidden": hidden.to_dict(), "scenarios": rows,
                                                      "bad_captures": list(BAD_CAPTURES),
                                                      "code": _code()}, indent=1, default=_plain) + "\n")
    ok = all(r["agrees"] and r["result"] == "SUCCESS" and all(p.get("passed") for p in r["proof"].values()) for r in rows)
    print("ALL GREEN" if ok else "NOT ALL GREEN", flush=True)
    return 0 if ok else 1


def _code() -> dict:
    def sha(path):
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
    return {"robot_skills": sha(REPO) + ("+uncommitted" if dirty.strip() else ""), "robot_bt": sha(Path.home() / "robot_behaviour_tree"),
            "sim2real": sha(Path.home() / "sim2real"), "hand_eye_box": HAND_EYE_PIN}


if __name__ == "__main__":
    sys.exit(main())
