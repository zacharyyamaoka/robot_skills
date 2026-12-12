"""Every Deployment Acceptance Test gate, one frozen record each, grouped by the model type that owns it.

WHY (Zach, Daily Note - Nov 30 2026): "for each robot model type ... describe at what point we would say that the
deployment is ready. Like all of its gates are passing ... make a series of gates for each robot model type." And from
the same note ("Climbing the deployment ladder"): "there could be different types of cells and lines ... each of those
can have their own separate models, with their own acceptance tests".

A gate names the existing thing that proves it (`check`, a real symbol: a robot_skills skill, a robot_diagnostics
catalog entry or stock function, a sim2real gate, a robot_skills leaf or subtree). `check=None` means nothing in the code
proves it yet: on a robot it reports `not_run`, never `pass`.

provenance: "his" (Zach said the number), "his code" (the number is already in his code), "agent" (an agent's
default), "proposed" (an agent's proposal: Zach to confirm), "standard" (a cited standard or contract practice).
placement: "in_place" (re-run inside every bigger assembly
that contains this one) or "isolated" (only run on this assembly alone; a bigger assembly reads the stored result).
witness: "auto" or "human" (a person must watch or sign).

His "isolated vs in place" is FAT vs SAT (IEC 62381): an isolated gate is the factory acceptance test of the
sub-assembly, run once on it alone; an in_place gate is re-run at site acceptance inside every bigger assembly,
because installing it can change the answer. Skip-repeat rule: an isolated (FAT) gate is never repeated in place;
a gate that install can affect is in_place by definition.

scope (NASA SEH acceptance vs qualification; GAMP IQ/OQ/PQ): "acceptance" = every unit, the cheap subset;
"qualification" = once per design, stress and margin (a thermal burst, injected-fault and limit probes).
rerun_after: what invalidates a pass (power_cycle, software_update, reassembly, calibration_age). valid_for_s: how long
a pass stays green (None = until a rerun_after trigger); an older pass reads "stale", which rolls up as amber
(ROS diagnostic_aggregator's STALE). p_fail: a static prior of failing; within a stage gates run in order of
p_fail / budget_s, most likely-to-fail-per-second first (fail fast). survives_install: a pass measured before the unit
went into its slot still counts there (models.py, Linked Deployments: evidence follows the unit's serial).

Ids are unique per model type; a typed model's gates extend its rung's base set (models.py), never replace them.
"""

from __future__ import annotations

from dataclasses import dataclass

# WHY "safety" between lifecycle and wear_in (ISO 10218-2:2025 verification and validation, human-witnessed): E-stop and
# interlock gates are their own stage, run once the thing survives its lifecycle tests and before hours of wear-in.
STAGES = ("identity", "bringup", "health", "performance", "lifecycle", "safety", "wear_in", "operations")
RUNGS = ("servo", "pendulum", "arm", "station", "cell", "line", "facility")
PROVENANCES = ("his", "his code", "standard", "agent", "proposed")
SCOPES = ("acceptance", "qualification")
TRIGGERS = ("power_cycle", "software_update", "reassembly", "calibration_age")
PLACEMENTS = ("in_place", "isolated")
WITNESSES = ("auto", "human")

SPEC = "zach_brain Sources/Daily Notes/Daily Note - Nov 30 2026.md (Deployment Acceptance Tests, line 2633; ladder, 2712)"
STAIRCASE = "bam_ws src/dev/staircase_cell_agent OBJECTIVES.md (ruler v1, 2026-11-25)"
SORTING_ROW = "bam_ws src/dev/sorting_row_cell_agent OBJECTIVES.md (ruler v1, 2026-11-25)"
FACILITY_MODEL = "bam_ws src/dev/waste_facility_agent ruler/vendor/bam_facility_model"


@dataclass(frozen=True)
class Gate:
    id: str
    rung: str  # the ladder rung of the model that owns it
    model: str  # the model type that owns it ("servo", "staircase_cell", ...)
    title: str  # plain words
    stage: str
    check: str | None  # the real symbol that proves it; None = nothing yet (not_run on a robot)
    target: str  # with its unit
    provenance: str
    placement: str
    witness: str
    budget_s: float  # how long it may take on the robot
    injected_fault: str  # how to make it go red
    when: str | None = None  # only if, e.g. "the robot has a gripper"
    scope: str = "acceptance"
    rerun_after: tuple[str, ...] = ()
    valid_for_s: float | None = None
    p_fail: float = 0.1
    # Does a pass survive installing the unit somewhere else? None = the placement's default: isolated (FAT, intrinsic
    # to the unit: gravity torque, thermal burst) carries over; in_place (SAT, depends on the mount) does not.
    survives_install: bool | None = None

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"{self.id}: stage {self.stage!r} not in {STAGES}")
        if self.rung not in RUNGS:
            raise ValueError(f"{self.id}: rung {self.rung!r} not in {RUNGS}")
        for name, value, allowed in (("provenance", self.provenance, PROVENANCES),
                                     ("placement", self.placement, PLACEMENTS), ("witness", self.witness, WITNESSES)):
            if value not in allowed:
                raise ValueError(f"{self.id}: {name} {value!r} not in {allowed}")
        if self.scope not in SCOPES:
            raise ValueError(f"{self.id}: scope {self.scope!r} not in {SCOPES}")
        if not set(self.rerun_after) <= set(TRIGGERS):
            raise ValueError(f"{self.id}: rerun_after {self.rerun_after} not within {TRIGGERS}")
        if not 0 < self.p_fail < 1:
            raise ValueError(f"{self.id}: p_fail must be in (0, 1)")
        if self.survives_install is None:
            object.__setattr__(self, "survives_install", self.placement == "isolated")
        if not self.budget_s > 0:
            raise ValueError(f"{self.id}: budget_s must be > 0")
        if not self.injected_fault.strip():
            raise ValueError(f"{self.id}: every gate needs an injected_fault")


DAY = 86400.0
# Static priors per stage (agent defaults until field data): what invalidates a pass, how long a pass stays fresh, and
# how likely the gate is to fail. A row's trailing dict overrides any of them.
STAGE_DEFAULTS = {
    "identity": {"rerun_after": ("software_update", "reassembly"), "valid_for_s": None, "p_fail": 0.05},
    "bringup": {"rerun_after": ("power_cycle", "reassembly", "software_update"), "valid_for_s": None, "p_fail": 0.15},
    "health": {"rerun_after": ("power_cycle",), "valid_for_s": 1 * DAY, "p_fail": 0.1},
    "performance": {"rerun_after": ("reassembly", "calibration_age", "software_update"), "valid_for_s": 90 * DAY,
                    "p_fail": 0.2},
    "lifecycle": {"rerun_after": ("software_update", "reassembly"), "valid_for_s": 180 * DAY, "p_fail": 0.2},
    "safety": {"rerun_after": ("reassembly", "software_update"), "valid_for_s": 365 * DAY, "p_fail": 0.1},
    "wear_in": {"rerun_after": ("reassembly",), "valid_for_s": None, "p_fail": 0.25},
    "operations": {"rerun_after": ("software_update",), "valid_for_s": 30 * DAY, "p_fail": 0.1},
}


def _gates(rung: str, model: str, rows: list[tuple]) -> tuple[Gate, ...]:
    out = []
    for row in rows:
        gate_id, title, stage, check, target, provenance, placement, witness, budget_s, fault, *rest = row
        when = next((r for r in rest if isinstance(r, str)), None)
        extra = {**STAGE_DEFAULTS[stage], **next((r for r in rest if isinstance(r, dict)), {})}
        out.append(Gate(gate_id, rung, model, title, stage, check, target, provenance, placement, witness,
                        float(budget_s), fault, when, **extra))
    return tuple(out)


QUAL = {"scope": "qualification"}
COMMISSIONING = ("/home/bam/commissioning_agent BT (done when ready_share = 1.0 with 0 silent wrong) via robot_bt "
                 "subtree PreflightCheck")
WARM_UP = "policy: zach_brain AGENT - Warm Up.md (a false pass is worse than a false fail)"


H, M_ = 3600.0, 60.0

# ---- servo ----------------------------------------------------------------------------------------------------------
SERVO = _gates("servo", "servo", [
    ("S1", "Answers on its CAN id with the firmware of record", "identity",
     "robot_diagnostics.stock.boot.BootStamp (board uuid + boot record)", "CAN id and firmware == record",
     "his", "in_place", "auto", 10, "flash a different firmware version / answer on another CAN id"),
    # WHY a check now (2026-12-02, the rack's real acceptance driver): bam_rack_twin's config-check reads every record key
    # read-only and diffs it with its tolerance rules; it was None only because no driver called it
    ("S2", "Board config equals the config of record", "identity",
     "bam_rack_twin.hardware.configcheck (config-check: the live config against the deployment record, read-only)",
     "config diff empty",
     "his", "in_place", "auto", 15, "change one board parameter (e.g. servo.pid_position.kp) from the record"),
    ("S3", "Encoder reads and the direction sign matches the description", "bringup",
     "robot_skills.skills.home.sign_check.identify_sign", "sign == description", "his", "in_place", "auto", 30,
     "flip the motor direction in the board config"),
    # WHY the free-joint clause (proposed, awaiting Zach; docs/peps "free-joint empty home"): Zach 2026-11-29, "the homing for
    # a free joint with no load should just be empty/void". A free joint has no home to repeat; what is proved is that
    # homing it does nothing (acceptance.empty_home). A joint not declared free keeps the sigma rule, unchanged.
    ("S4", "Homes repeatably: spread of 5 homes within its stop allocation", "bringup",
     "robot_skills.skills.home.base.Home + sim2real.cards.servo_gates.STOP_ALLOCATION_MRAD; a declared-free joint: "
     "robot_skills.tasks.acceptance.empty_home.empty_home_verdict",
     "sigma of 5 homes <= STOP_ALLOCATION_MRAD[can id] (3.6 / 6.7 / 10 mrad); a joint its deployment declares free: "
     "5 empty-home calls, each with no command, no define and the reference unchanged", "his code", "in_place", "auto", 150,
     "add noise to the homing zero (a loose encoder magnet)"),
    ("S5", "Diagnostics stay clean over the run", "health",
     "robot_diagnostics.catalog servo.* entries + robot_diagnostics.stock.health.fault_codes", "no FAIL",
     "his code", "in_place", "auto", 20, "inject a hard fault code (32-50) into the fault channel"),
    ("S6", "Unit twin gates T1 T2 T5 T6 pass", "performance",
     "sim2real.metrics.servo_gates.evaluate (UNIT_GATES T1 T2 T5 T6; bam_rack_twin G4 unit rule)",
     "T1 T2 T5 T6 pass", "his code", "isolated", "auto", 1800, "perturb the twin's friction so T2 fails"),
    ("S7", "Unloaded thermal burst stays under the winding cap; thermistor plausible", "performance",
     "robot_skills.skills.system_id.thermal.identify_thermal (+ robot_thermal_performance caps)",
     "winding temperature < cap; thermistor within 5 degC of the model", "his code", "isolated", "auto", 900,
     "lower the winding cap below the burst's peak", QUAL),
    ("S8", "Power cycle: reboot detected, re-homed to READY", "lifecycle",
     "robot_skills leaf BoardsKeptPowerSinceHoming (board_boot_verdict REBOOTED) + subtree PreflightCheck (on the rack: "
     "moteus_servo.boot_stamp around moteus_servo.diagnostics act reboot, robot_diagnostics classify_boot)",
     "REBOOTED detected, READY again", "his", "isolated", "auto", 120,
     "make board_boot_verdict report SAME_BOOT after a real power cut"),
    ("S9", "30 min sweep: no faults, under the cap, homing drift within S4", "wear_in",
     "robot_diagnostics.stock.health.fault_codes + servo.thermal; " + WARM_UP, "0 faults, temp < cap, drift <= S4 target",
     "proposed", "isolated", "auto", 30 * M_, "inject one fault code mid-sweep"),
])

# ---- pendulum (child: its servo) ------------------------------------------------------------------------------------
PENDULUM = _gates("pendulum", "pendulum", [
    # WHY the unit's calibrated value of record (2026-12-02, the dispatcher): P1 catches a CHANGED link (its +10 % mass fault), not CAD
    # error; the old target quoted "4.66 N.m measured" (the 10-23 sweep) with no source, and CAD v1's 4.24 sits 3 % above this unit
    ("P1", "Gravity torque m*g*r within 5 % of the description", "identity",
     "robot_skills.skills.system_id.mass_id.identify_masses (on the rack: the runner's staircase holds, both sides paired)",
     "|m*g*r - calibrated value of record| <= 5 % (pendulum_can11: twin of record can11-k800a 4.12 N.m, sha256 11812f20; "
     "pendulum_can15: twin of record can15-r10a 0.117 N.m)",
     "his", "in_place", "auto", 120, "add a 10 % mass to the link"),
    ("P2", "Comes up from cold on its own", "bringup", COMMISSIONING + " (calibrate, home, electrical ramp)",
     "PreflightCheck SUCCESS from cold", "his", "in_place", "auto", 120, "make Home fail (unplug the encoder)"),
    ("P3", "Hanging zero camera-checked against the ArUco tags", "bringup",
     "robot_skills.skills.calibrate.aruco_check.identify_as_built", "within 1 deg", "his", "in_place", "auto", 60,
     "offset the stored hanging zero by 2 deg"),
    # WHY a snag, not a halved kp (2026-12-02, the twin and the rack agree): with the model feed-forward carrying the motion,
    # halving kp does not make CAN 11 lag (real 11-29 at kp 400: 0.42 deg at 422 deg/s vs 0.39 deg at kp 800 on 11-30; the
    # twin at the 1.0 rung: 0.87 deg at kp 400 vs 1.15 deg at kp 800), and a changed kp is S2's catch (config diff). A joint
    # that is caught is what CheckTrackingError is for (its docstring), so the fault is the thing it must see.
    ("P4", "Tracks at time factor 1.0", "performance", "robot_skills leaf CheckTrackingError",
     "peak tracking error <= max_tracking_error_deg", "his code", "in_place", "auto", 120,
     "snag the cable: a drag as strong as the link's own weight (m g r of friction) so it lags"),
    ("P5", "Speed ladder 0.1 -> 1.0 completes, bus voltage under max", "performance",
     "robot_skills tree SpeedLadder + leaf CheckBusHealth", "every rung completes; peak bus V <= max_bus_voltage_v",
     "his code", "in_place", "auto", 300, "lower max_bus_voltage_v below the regen spike"),
    ("P6", "Twin fidelity T2 split on the station", "performance",
     "sim2real.metrics.servo_gates.evaluate T2 (robot_diagnostics servo.twin_fidelity_split)",
     "T2 split <= 1.5 x floor (moves) and hold offset", "his code", "isolated", "auto", 1800,
     "replay the twin with the wrong link mass", {"survives_install": False}),
    ("P7", "Unplug + replug: READY within 120 s, no human", "lifecycle",
     "robot_skills tree PreflightCheck after a power cycle", "READY <= 120 s, unattended", "his", "isolated", "auto",
     180, "cut power and skip re-homing (clear the power-cycle flag)"),
    # WHY a check now (2026-12-02): the rack's runner runs from a pinned git-archive tree (rack_launch REAL_COMMAND.txt), so an
    # update is a new pinned tree and a rollback the previous one; with no check this gate kept every pendulum DAT from ever
    # reaching wear_in and operations (a not_run stops its stage)
    ("P8", "Software update then rollback, P2 passes after each", "lifecycle",
     "sim2real.hardware.pendulum_acceptance update_and_rollback (a new pinned runner tree, then the previous; P2 after each)",
     "P2 green after update and after rollback", "his", "isolated", "auto", 600,
     "ship an update that breaks the homing import"),
    ("P9", "Injected faults (script crash, guard trip) recover on the next preflight", "lifecycle",
     "robot_skills leaf RecoverToReady (robot_skills.skills.recover.recovery.recover_to_ready)",
     "next PreflightCheck READY after each fault", "his", "isolated", "auto", 300,
     "make recover_to_ready return False", QUAL),
    ("P10", "2 h duty cycle: zero faults, tracking drift <= 20 %", "wear_in",
     "robot_skills leaf CheckTrackingError over the duty cycle + robot_diagnostics fault_codes; " + WARM_UP,
     "0 faults; P4 error drift <= 20 %", "his", "isolated", "auto", 2 * H, "inject a fault code at 1 h"),
    ("P11", "Own computer, in the fleet viewer, remote control, stamped state saved", "operations",
     "robot_bt.session.save_state (stamped state) + Robot Activity (the fleet's sampler heartbeat, its registry's brain = this host); "
     "remote control: nothing yet for a pendulum station", "all four true", "his", "isolated",
     "auto", 300, "stop the fleet heartbeat"),
])

# ---- pendulum rack (children: one station per slot on a shared bus) -------------------------------------------------
# WHY its own model: the One Dof Test Rack is "pendulum arms sharing one bus" (Zach, Nov 30); its own gates are what
# the shared bus and frame add. Each station is a slot holding a unit (Linked Deployments, Proposal 3).
PENDULUM_RACK = _gates("pendulum", "pendulum_rack", [
    ("R1", "Every slot's board answers on the shared bus with its uuid of record", "identity",
     "robot_diagnostics.stock.boot.BootStamp per slot (adapter 272813EF)", "every installed unit answers, uuid == install",
     "his", "in_place", "auto", 30, "put a board with another uuid in a slot"),
    # WHY the free-station clause: S4's (above); proposed, awaiting Zach.
    ("R2", "Every station to READY from cold, one at a time", "bringup",
     COMMISSIONING + "; a declared-free station: robot_skills.tasks.acceptance.empty_home.station_ready",
     "every installed station READY (a station declared free: READY = its empty home verified, as S4)", "his",
     "in_place", "auto", 600, "leave one station unhomed"),
    ("R3", "Shared bus voltage stays under max with all stations moving", "performance",
     "robot_skills leaf CheckBusHealth", "peak bus V <= max_bus_voltage_v", "his code", "in_place", "auto", 300,
     "lower max_bus_voltage_v below the regen spike"),
])

# ---- arm (children: one servo per joint) ----------------------------------------------------------------------------
ARM = _gates("arm", "arm", [
    ("A1", "Every board on its bus id with the config of record", "identity",
     "robot_diagnostics.stock.boot.BootStamp per board", "every board present, config diff empty", "his",
     "in_place", "auto", 30, "swap two boards' CAN ids"),
    ("A2", "Comes up from cold, collision scene verified", "bringup",
     COMMISSIONING + " (incl. VerifyCollisionScene)", "PreflightCheck SUCCESS from cold, scene verified",
     "his", "in_place", "auto", 300, "change the scene revision without re-verifying it"),
    ("A3", "Kinematic calibration residual within target", "performance",
     "robot_skills.skills.calibrate.kinematic.identify_kinematics", "residual <= 2 mm", "proposed", "isolated", "auto", 1200,
     "offset one joint zero by 1 deg"),
    ("A4", "ISO 9283 pose repeatability RP and accuracy AP within the tool gate", "performance",
     "robot_diagnostics.stock.iso9283.pose_accuracy",
     "ISO 9283: 30 cycles, 5 poses in the largest cube, one-way approach, RP = l-bar + 3S; RP and AP <= 5 mm "
     "(his tool gate)", "standard", "in_place", "auto", 3600,
     "offset one joint zero by 1 deg"),
    ("A5", "Full speed ladder with tracking + bus health", "performance",
     "robot_skills tree SpeedLadder + leaves CheckTrackingError, CheckBusHealth", "every rung completes",
     "his code", "in_place", "auto", 600, "halve one joint's kp"),
    ("A6", "Claw cycles N times, bus stops found", "performance",
     "robot_skills.skills.pick_place.claw.cycle.identify_bus_stops", "100 cycles, both stops found", "proposed", "isolated",
     "auto", 600, "block the claw half-open", "the robot has a gripper"),
    ("A7", "Power cycle -> READY unattended", "lifecycle", "robot_skills tree PreflightCheck after a power cycle",
     "READY, no human", "his", "isolated", "auto", 600, "cut power and clear the power-cycle flag"),
    ("A8", "Recover to READY from N injected bad states (near fold, fault)", "lifecycle",
     "robot_skills.skills.recover.recovery.recover_to_ready (+ recover.five_bar.FoldEscape)", "READY from every state",
     "his", "isolated", "auto", 900, "start inside the near-fold refusal region", QUAL),
    ("A9", "Software update + rollback", "lifecycle", None, "A2 green after each", "his", "isolated", "auto", 900,
     "ship an update that breaks the homing import"),
    ("A12", "Protective stop halts the arm (risk assessment, ISO 10218-2)", "safety", None,
     "stop within the risk assessment's stopping time", "standard", "isolated", "human", 600,
     "slow the brake release (delay the stop command 1 s)"),
    ("A10", "4 h pick/place duty cycle: zero faults, thermal under caps, RP drift <= 20 %", "wear_in",
     "robot_diagnostics fault_codes + servo.thermal + stock.iso9283; " + WARM_UP, "0 faults; RP drift <= 20 %", "his",
     "isolated", "auto", 4 * H, "inject a fault code at 2 h"),
    ("A11", "Own computer, fleet viewer, remote", "operations", None, "all true", "his", "isolated", "auto", 300,
     "stop the fleet heartbeat"),
])

# ---- station (children: arm + its sensors): one pick point on a belt ------------------------------------------------
STATION = _gates("station", "station", [
    # WHY a check now (2026-12-11, lane "North Shore M1 (Connected) in sim"): driver_moteus tools/north_shore_acceptance.py
    # places the station's arm boards, camera and belt drive, each on its twin in its typed robot_components component, in
    # ONE like_keras Deployment and matches identity + readback against the record (the pilot C1's judge); its
    # unplugged-camera control turns ST1 red. The target is unchanged (draft).
    ("ST1", "Arm + camera + belt segment of record present", "identity",
     "driver_moteus tools/north_shore_acceptance.py (station devices on one like_keras Deployment: identity + readback)",
     "every device of record answers", "his", "in_place", "auto", 30, "unplug the camera"),
    ("ST2", "Comes up from cold incl. scene", "bringup", "robot_skills tree PreflightCheck (ScanScene, VerifyCollisionScene)",
     "PreflightCheck SUCCESS, scene verified", "his", "in_place", "auto", 300, "move a bracket into the scene"),
    ("ST3", "Hand-eye residual within target", "performance", "robot_skills.skills.calibrate.hand_eye.identify_hand_eye",
     "residual <= 5 mm (the 5 mm tool gate)", "proposed", "in_place", "auto", 600, "bump the camera mount"),
    ("ST4", "Picks a known test set off the belt", "performance", None,
     "success >= 90 %, cycle <= 3 s", "proposed", "isolated", "auto", 1800, "dull the claw grip"),
    ("ST5", "Station E-stop stops the arm", "safety", None, "stops within 0.5 s", "proposed", "isolated", "human",
     300, "bridge the E-stop contact"),
    ("ST6", "4 h of picking", "wear_in", WARM_UP, "0 faults, success within 5 % of ST4", "proposed", "isolated", "auto",
     4 * H, "inject a fault code at 2 h"),
])

# ---- cell (base; children: stations / arms) -------------------------------------------------------------------------
CELL = _gates("cell", "cell", [
    # WHY a check now (2026-12-10, lane "Pilot cell M1 · gate C1 on a whole-deployment twin"): driver_moteus runs the pilot
    # cell's devices of record, each on its twin in its typed robot_components component, in ONE like_keras Deployment and
    # matches each one's identity + readback against the record; its unplugged-belt control turns C1 red. The target is
    # unchanged (draft); a real run still needs a real-hardware driver for every device.
    ("C1", "Every device of the system/wiring description present", "identity",
     "driver_moteus.pilot_cell_acceptance (bam_fb_pilot_nov_28_2026 on a whole-deployment twin: identity + readback per "
     "device through one like_keras Deployment)",
     "cameras, belts, PCs all answer", "his", "in_place", "auto", 60, "unplug one belt drive"),
    ("C2", "Whole cell to READY from cold", "bringup", "robot_skills tree PreflightCheck per station + cell PLC",
     "READY from cold", "his", "in_place", "auto", 600, "leave one station unhomed"),
    ("C4", "Belt plane and speed within target", "performance", "robot_skills.skills.calibrate.belt_plane.identify_belt_plane",
     "plane residual <= 5 mm; speed within 5 % of set", "proposed", "in_place", "auto", 600,
     "change the belt VFD set speed by 10 %"),
    ("C6", "E-stop / interlocks stop motion", "safety", None, "all motion stops within 0.5 s", "proposed",
     "isolated", "human", 900, "bridge one interlock"),
    ("C7", "Power AND network loss -> recovers", "lifecycle", "robot_skills tree PreflightCheck after a power cycle",
     "READY again, unattended", "his", "isolated", "auto", 1200, "pull the network cable and skip the reconnect"),
    ("C8", "Whole-cell update + rollback", "lifecycle", None, "C2 green after each", "his", "isolated", "auto", 1800,
     "ship an update that breaks a station's homing"),
    ("C9", "Loaded run of at least 10 h, KPIs in spec", "wear_in", WARM_UP,
     "every typed KPI in spec over >= 10 h loaded (conveyor/cell acceptance practice)", "standard", "isolated",
     "auto", 10 * H, "slow the belt by 20 % mid-shift"),
    ("C10", "Fleet-visible, remote monitoring, logs uploading", "operations", None, "all true", "his", "isolated",
     "auto", 600, "stop the log uploader"),
])

PICK_CELL = _gates("cell", "pick_cell", [
    ("PC1", "Pick test set through the whole cell", "performance", None,
     "success rate >= 90 %, cycle time <= 3 s", "proposed", "isolated", "auto", 3600,
     "feed objects outside the grasp library"),
])

# WHY these: the staircase box's own ruler (frozen gates `throughput`, `spill`, `item_size`, `fits_*`) is what "a good
# staircase" means; on a built one they become measured gates. Its objective, transfer_cost_cad_per_t, is a design
# metric, priced from the measured availability (SC4).
STAIRCASE_CELL = _gates("cell", "staircase_cell", [
    ("SC1", "Fits its envelope as built", "identity", f"{STAIRCASE} gates fits_length / fits_width / fits_height",
     "length, width, height <= the case's envelope (40 ft HC: 12.032 x 2.352 m inside)", "his code", "in_place", "human",
     600, "measure against a 20 ft container's envelope"),
    ("SC2", "Carries the flow at peak", "performance", f"{STAIRCASE} gate throughput",
     "measured t/h >= case t/h x peak factor (North Shore: 20 t/h case)", "his code", "isolated", "auto", 3600,
     "slow the lift to 25 ft/min"),
    ("SC3", "Spills at most 1 %", "performance", f"{STAIRCASE} gate spill", "spill share <= 1 % (params.spill.spill_share_max)",
     "his code", "isolated", "auto", 3600, "overfill the deck by 30 %"),
    ("SC4", "Passes the largest item and jams within the model", "performance", f"{STAIRCASE} gates item_size, item_mass; jams_per_kt",
     "600 mm item passes; jams/kt <= the type's jams_per_kt", "his code", "isolated", "auto", 1800,
     "feed a 900 mm item", QUAL),
])

# WHY these: the sorting row box's floors (Pressley 2015 Table 5 recovery, bale-grade purity) are its spec; on a built
# row they are measured over a weighed run instead of modelled.
SORTING_ROW_CELL = _gates("cell", "sorting_row_cell", [
    ("SR1", "Belt speed under fly-off and every station's rating", "identity", f"{SORTING_ROW} gate belt_speed_ok",
     "speed <= fly_off_speed_m_s and every part's max_belt_speed_m_s", "his code", "in_place", "auto", 120,
     "set the belt 20 % above fly-off"),
    ("SR2", "Burden within the belt's layers", "performance", f"{SORTING_ROW} gate burden_ok",
     "burden depth <= belt.max_burden_layers", "his code", "in_place", "auto", 600, "double the feed rate"),
    ("SR3", "Recovery per target at the floor", "performance", f"{SORTING_ROW} gate recovery_floor",
     "PET 0.83, HDPE 0.83, Al 0.87 (mixed-waste MRF, garbage) / 0.98 0.98 0.97 (single stream)", "his code",
     "isolated", "auto", 2 * H, "remove one station from the row"),
    ("SR4", "Purity per target at the bale grade", "performance", f"{SORTING_ROW} gate purity_floor",
     "PET 0.94, HDPE 0.95, Al 0.95", "his code", "isolated", "auto", 2 * H, "mis-route HDPE into the PET bin"),
])

BALER_CELL = _gates("cell", "baler_cell", [
    ("B1", "Bale density and weight in spec", "performance", None, "bale >= 400 kg, density >= 500 kg/m3",
     "proposed", "isolated", "auto", 1800, "lower the ram pressure"),
    ("B2", "Tie / wrap success", "performance", None, ">= 99 % of bales tied", "proposed", "isolated", "auto", 1800,
     "run out of wire"),
    ("B3", "Door and ram interlocks stop the ram", "safety", None, "ram stops with the door open", "proposed",
     "isolated", "human", 600, "bridge the door switch"),
    ("B4", "Cycle time", "performance", None, "<= 120 s per bale", "proposed", "isolated", "auto", 1200,
     "throttle the hydraulic pump"),
])

# ---- line (base; children: cells AND/OR lines) ----------------------------------------------------------------------
LINE = _gates("line", "line", [
    # WHY a check now (2026-12-11, same lane): it judges each cell of record present on the facility's one network; the
    # handshake half has no ready-signal port yet, so it reads not_run there and L1 can be partial, never pass. Target
    # unchanged (draft).
    ("L1", "Every cell/line of record present and handshaking", "identity",
     "driver_moteus tools/north_shore_acceptance.py (each cell's devices present on one like_keras Deployment; "
     "handshake not yet judged)",
     "upstream/downstream ready signals answer", "his", "in_place", "auto", 120, "drop one cell's ready signal"),
    # WHY a check now (2026-12-11, lane "North Shore M2 (Calibrated) in sim"): driver_moteus
    # tools/north_shore_m2_acceptance.py composes each machine's cold bring-up downstream first through robot_components'
    # ReadySignal in one like_keras Deployment; a machine still not_run makes L2 partial, never pass; its upstream-first
    # control turns L2 red. Target unchanged (draft). The bringup stage's PreflightCheck (an arm preflight) still runs
    # first, so a line whose arm cannot cold-home records L2 not_run.
    ("L2", "Whole line up from cold, downstream first", "bringup",
     "driver_moteus tools/north_shore_m2_acceptance.py (each machine's cold bring-up composed downstream first through "
     "robot_components ReadySignal)", "READY from cold in order", "his",
     "in_place", "auto", 1200, "start upstream first"),
    ("L3", "Material balance: mass in = sum of mass out per stream", "performance", None,
     "within 2 % over a weighed run", "proposed", "isolated", "auto", 2 * H, "divert one stream off the scales"),
    ("L4", "Throughput", "performance", f"{FACILITY_MODEL} black_boxes.line_sizing",
     ">= 20 t/h (North Shore case, staircase_cell_agent transfer-specs v1)", "his code", "isolated", "auto", 2 * H,
     "slow the infeed belt"),
    ("L5", "Purity and recovery per output stream", "performance", None,
     "purity >= 95 %, recovery >= 90 % per stream (NSF robotic MRF modelling assumption)", "proposed", "isolated", "auto", 2 * H, "stop one sorting station"),
    ("L6", "A jam or a stopped cell: upstream holds, nothing spills, restarts", "lifecycle", None,
     "upstream holds within 2 s, 0 kg spilled, auto restart", "proposed", "isolated", "auto", 1800,
     "stop one child cell"),
    ("L7", "Line E-stop chain stops every cell", "safety", None, "every cell stops within 1 s", "proposed",
     "isolated", "human", 900, "bridge one cell out of the E-stop chain"),
    ("L8", "One 8 h shift at rate", "wear_in", None, "throughput and purity in spec over 8 h", "his", "isolated",
     "auto", 8 * H, "slow one cell by 20 % mid-shift"),
    ("L9", "Line KPIs live in the fleet view", "operations", None, "t/h, purity, uptime live", "his", "isolated",
     "auto", 600, "stop the KPI publisher"),
])

SORTING_LINE = _gates("line", "sorting_line", [
    ("SL1", "Per-commodity purity", "performance", f"{SORTING_ROW} purity_floor, per commodity",
     "PET 0.94, HDPE 0.95, Al 0.95", "his code", "isolated", "auto", 2 * H, "mis-route HDPE into the PET bin"),
    ("SL2", "Per-commodity recovery", "performance", f"{FACILITY_MODEL} black_boxes.line_sizing (recovery_target)",
     ">= 0.80 of targets (North Shore recovery_target, a canvas default)", "his code", "isolated", "auto", 2 * H,
     "stop one sorting station"),
])

# ---- facility (children: lines) -------------------------------------------------------------------------------------
FACILITY = _gates("facility", "facility", [
    ("F1", "Reliability window: 30 days, pre-declared, continuous", "performance", None,
     "availability >= 95 % over a continuous, pre-declared 30-day window (energy-from-waste contract practice, "
     "Durham York); not a 72 h run-off", "standard", "isolated", "auto", 30 * DAY, "stop the line 2 days in the window"),
    ("F5", "Throughput test: 5 days at contract rate", "performance", None,
     "contract t/h sustained over a 5-day test (Durham York practice)", "standard", "isolated", "auto", 5 * DAY,
     "run below contract rate"),
    ("F2", "Safety sign-off (risk assessment, ISO 10218-2)", "safety", None, "signed", "his", "isolated", "human",
     8 * H, "leave one hazard unmitigated in the risk assessment"),
    ("F3", "Remote support, alerts reach on-call", "operations", None, "a test alert acknowledged within 15 min",
     "his", "isolated", "auto", 1800, "point the pager at a dead address"),
    ("F4", "Customer sign-off (the result's accepted_by)", "operations", None, "signed: accepted_by set", "his",
     "isolated", "human", 3600,
     "withhold the signature"),
])

TRANSFER_STATION = _gates("facility", "transfer_station", [
    ("TS1", "Annual tonnage handled at the site's rate", "performance", f"{FACILITY_MODEL} r0/sites.py north_shore_site",
     "123,170 t/yr garbage (North Shore 2024) at the station's open hours", "his code", "isolated", "auto", 72 * H,
     "close one tipping bay"),
    ("TS2", "Residue to disposal within the site model", "performance", f"{FACILITY_MODEL} r0/sites.py north_shore_disposal",
     "residue share <= the model's", "proposed", "isolated", "auto", 72 * H, "bypass the sorting line"),
])

ALL = (SERVO + PENDULUM + PENDULUM_RACK + ARM + STATION + CELL + PICK_CELL + STAIRCASE_CELL + SORTING_ROW_CELL + BALER_CELL + LINE
       + SORTING_LINE + FACILITY + TRANSFER_STATION)

__all__ = ["ALL", "Gate", "PLACEMENTS", "PROVENANCES", "RUNGS", "SCOPES", "STAGES", "STAGE_DEFAULTS", "TRIGGERS",
           "WITNESSES"]
