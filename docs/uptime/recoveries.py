"""Write docs/uptime/recoveries.json: one row per arm fault kind of the census (fault_census.json), what Recover does
about it, the sim test that proves it and what that test measured.

The numbers come from pick_loop_agent's tests/test_bt_trees_stop.py, which writes them when RECOVERIES_MEASURED names
a file:

    cd ~/pick_loop_agent && RECOVERIES_MEASURED=/tmp/measured.json uv run pytest -q tests/test_bt_trees_stop.py -k "watchdog_trip or latched or off_ready or boards or must_not_clear or keeps_coming_back or collision"
    cd ~/bam_ws/src/core/robot_skills && python3 docs/uptime/recoveries.py --measured /tmp/measured.json --commits robot_skills=<sha> pick_loop_agent=<sha>

`recover_ms` per case is the gap without a command the kind's event logged (`no_command_s`: from the first refused
write until writes are taken again and the arm is held); `back_at_ready_ms` is from the fault until the arm rested at
READY again, the next pick's start.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from robot_skills.pick_loop.fault_kinds import EVENTS

HERE = Path(__file__).resolve().parent
TESTS = "pick_loop_agent tests/test_bt_trees_stop.py::"
LATCHED = TESTS + "test_a_latched_rig_fault_is_cleared_first_logged_and_the_loop_picks_on"
BRANCH = "Recover.xml ClearFirstOrWaitThenClear > ClearThenHold (IsALatchedStop -> AskTheCellToClear -> WaitHeld -> LogItsKind)"

#: kind -> the static half of its row; the measured half is filled from the test's numbers by case prefix
ROWS = [
    {"kind": "board_watchdog_mode11", "reason": "watchdog",
     "signature": "PlantTrip: CAN 11|12 mode 11 fault 104|0; J2 and C1 braked",
     "sim_test": TESTS + "test_a_watchdog_trip_is_reset_logged_and_the_loop_picks_on", "cases": ["watchdog/"],
     "status": "sim_proven",
     "why": "A board that got no command within its watchdog latches in mode 11 and takes only a STOP. The cell resets it "
            "(STOP + hold) first, then the tree waits for writes taken and logs watchdog_reset. A real fault code with the "
            "latch, or a fourth in 10 min, ends the run (the cell refuses)."},
    {"kind": "wrist_tracking_trip", "reason": "wrist_tracking",
     "signature": "PlantTrip: W1's|W3's error stepped -0.62 deg in one tick (over 0.45 + 0.10 for a reply 22.6 ms late) | "
                  "W1 is +1.22 deg off its commanded position (over 1.2): the wrist lost track",
     "sim_test": LATCHED + "[wrist-*]", "cases": ["wrist/"], "status": "sim_proven",
     "why": "A controlled stop: every drive held where measured, writes refused until take_over (full_arm.py:1351 "
            "_hold_all; fivebar_plant.py:2139). The cell takes the hold over (trip_recover.py's step 1), the tree "
            "settles the hand and walks to READY from the hold. A real board fault code or a fourth trip in 10 min "
            "(trip_recover's N = 3) ends the run."},
    {"kind": "bus_exchange_timeout", "reason": "bus_timeout",
     "signature": "PlantTrip: bus exchange failed (TimeoutError) after 0.151 s; a controlled stop: J2 and C1 held | ...; J2 "
                  "and C1 braked | held start: the hold exchange failed (TimeoutError)",
     "sim_test": LATCHED + "[bus_held-*] and [bus_braked-*]", "cases": ["bus_held/", "bus_braked/"],
     "status": "sim_proven",
     "why": "The plant holds on a lost frame (every board answers alone) and brakes when a board timed out during the "
            "stall (fivebar_plant.py _lost_exchange 2918-2972). The cell waits while the bus is silent (AskTheCellToClear "
            "RUNNING, the plant holding), then re-takes the boards. Silent past 2 s (BRAKE_BUS_GONE_S) or a real fault "
            "code ends the run: the adapter needs its own reset (RobotDx)."},
    {"kind": "handoff_off_ready", "reason": "off_ready",
     "signature": "RealRefused: REFUSED: the hand-off from arm-hold: off READY by {'C1': 7.89} deg (over 3 there)",
     "sim_test": TESTS + "test_an_arm_off_ready_is_reready_logged_and_the_loop_picks_on", "cases": ["off_ready/"],
     "status": "sim_proven",
     "why": "The held arm sagged off READY (bus lapses under arm-hold). The cell re-takes the hold at the MEASURED pose "
            "(no step) and Recover's ReadyFromHere walks it back to READY. Past arm-hold's 20 deg restore bound "
            "(fullarm_hold.py:259; a whole rotor turn is 36 deg) it is another pose or a re-latched board: the run ends. "
            "Proven at the run's start and while waiting at READY; mid-carry it is the controller's abort instead."},
    {"kind": "board_overtemp", "reason": "over_temperature",
     "signature": "PlantTrip: board temperature [60. 50.] degC at or above 60.0; a controlled stop",
     "sim_test": LATCHED + "[over_temperature-*]", "cases": ["over_temperature/"], "status": "sim_proven",
     "why": "A controlled stop held where measured. The cell holds until the board is under 50 degC (a 10 degC "
            "hysteresis under the 60 degC trip: fivebar_plant.py:389 board_trip_c = moteus' derate onset, "
            "fault_temperature 80 - temperature_margin 20, repick.py:6667-6669; 50 = envelope.py TEMP_LIMIT_C), then takes "
            "over. Not under 50 after 300 s held: the run ends. The recover time is the sim's cooling curve (Newton, "
            "tau 213 s fitted to 55.5 -> 48 degC in 60 s at READY), not the tree's."},
    {"kind": "boards_silent_at_start", "reason": "boards_silent_at_start",
     "signature": "REFUSED: the one-bus layout puts CAN [14, 15, 16] on fdcanusb ... did not answer there (CAN 14 silent "
                  "...); nothing was commanded",
     "sim_test": TESTS + "test_boards_silent_at_start_are_brought_back_by_the_reset_ladder_and_the_loop_picks_on",
     "cases": ["boards_silent/"], "status": "sim_proven",
     "why": "At open a rider board did not answer alone (fivebar_plant.py:1833 _check_layout; run 143136, 235 s lost). "
            "Nothing was commanded. The cell runs RobotDx's reset ladder (io-diagnostics `recover --owner-pid`, exit 0 "
            "answers / 3 owner re-probes), then re-takes the boards; the adapter is reset, never the boards "
            "(fdcanusb-wedge-self-reset). Still silent after 2 ladder runs, or exit 1 / 2 / 4: the run ends. The sim "
            "ladder takes 3 s (an assumption, not measured), so recover_ms is mostly that."},
    {"kind": "board_missing_reply", "reason": "board_missing_reply",
     "signature": "PlantTrip: CAN [17] did not reply; J2 and C1 braked, J1 left as it was, CAN [14, 15, 16] braked with "
                  "them (run 145431, 385 s) | CAN [13] did not reply; a controlled stop ... (a lost frame)",
     "sim_test": LATCHED + "[missing_reply_claw-*] and [missing_reply_c1-*]",
     "cases": ["missing_reply_claw/", "missing_reply_c1/"], "status": "sim_proven",
     "why": "One board's reply missing past the plant's lost-reply tolerance (fivebar_plant.py:2643-2646 _judge -> "
            "_lost_exchange 2918; lost_reply.py: 2 in a row or over 100 ms old). The probe asks each arm board alone: "
            "all alive holds (a lost frame), else it brakes; 145431 braked at the held start with every arm board in mode "
            "10 (the claw is not probed). Its own kind, not bus_timeout: the bus answers, so nothing is waited for. The "
            "cell re-takes the boards at once (STOP + hold where measured, arm-hold's and MoteusClaw.retake's re-take); "
            "the event's detail names the CAN id."},
    {"kind": "collision", "reason": "collision",
     "signature": "PlantTrip: collision on J2: residual +4.21 N·m over 3.60 N·m for 12 ms; gravity follow: every arm "
                  "drive follows gravity (J1 held where measured) until clear_collision (fault_kinds.COLLISION_WORDS, "
                  "bam_ws 790d6139e collision_follow.py:105)",
     "sim_test": TESTS + "test_a_collision_follows_gravity_is_released_where_pushed_readied_and_the_loop_picks_on",
     "cases": ["collision_pushed/", "collision_leaning/"], "status": "sim_proven",
     "why": "The always-on collision controller (bam_rack_twin collision_follow.py) latches GRAVITY FOLLOW (kp 0 + "
            "gravity FF + kd; Zach 2026-11-30: never hold pushing, never limp) and refuses every write. The plant's "
            "clear_collision refuses 'collision: arm still moving' while a drive is over 0.02 rad/s or a residual was over "
            "its contact line in the last 0.5 s (AskTheCellToClear RUNNING), then holds stiff where MEASURED; the tree "
            "walks to READY from there (8 / -6 deg pushed in the sim, no step) and, with an object held, places it from "
            "READY, never from where it was pushed (Zach 2026-12-03). recover_ms is mostly the scripted contact (0.4 s "
            "'pushed', 0.8 s 'leaning') plus the 0.5 s quiet line."},
]
NOT_AUTO = [
    {"kind": "wrist_tracking_trip with a real board fault", "reason": "wrist_tracking", "case": "wrist_board_fault/",
     "why": "fault code 32-50 with the trip (trip_recover.py:96-99 board_faults): a human looks first"},
    {"kind": "bus lost past the recovery window", "reason": "bus_timeout", "case": "bus_lost/",
     "why": "no reply for over 2 s (fivebar_plant.py:136-139 BRAKE_BUS_GONE_S): the adapter or bus needs its own reset"},
    {"kind": "over-temperature that will not cool", "reason": "over_temperature", "case": "over_temperature_stays/",
     "why": "still at or over 50 degC after the hold's cap (300 s; 5 s in the test)"},
    {"kind": "off READY by a rotor turn", "reason": "off_ready", "case": "off_ready_rotor_turn/",
     "why": "over arm-hold's 20 deg restore bound: another pose or a re-latched board, not a sag"},
    {"kind": "boards still silent after the reset ladder", "reason": "boards_silent_at_start",
     "case": "boards_still_silent/", "why": "2 RobotDx ladder runs (exit 3, owner re-probe) and still silent"},
    {"kind": "the reset ladder pages", "reason": "boards_silent_at_start", "case": "boards_ladder_pages/",
     "why": "RobotDx recover exit 4: a human is needed (exit 1 / 2 the same)"},
    {"kind": "one board missing its reply again and again", "reason": "board_missing_reply", "case": "missing_reply_repeats/",
     "sim_test": TESTS + "test_one_board_missing_its_reply_again_and_again_ends_the_run_naming_it",
     "why": "the same CAN id's 3rd missing-reply trip in 600 s (2 re-taken): its connector (the coordinator: every "
            "single-missing-reply trip was CAN 13, C1); the reason names the CAN id"},
    {"kind": "the board that missed its reply is silent alone", "reason": "board_missing_reply",
     "case": "missing_reply_board_gone/", "why": "still silent alone past 2 s: the board is gone (power, connector)"},
    {"kind": "a collision not clear within await_clear's window", "reason": "collision", "case": "collision_stays/",
     "sim_test": TESTS + "test_a_collision_still_in_contact_past_its_window_ends_the_run_with_its_reason",
     "why": "clear_collision still refuses after await_clear's CLEAR_WAIT_S (15 s; 2 s in the test): something keeps "
            "pushing, the refusal stands, the arm is left following and a human looks"},
    {"kind": "the same kind past the cap", "reason": "wrist_tracking",
     "case": None, "sim_test": TESTS + "test_a_wrist_trip_that_keeps_coming_back_ends_the_run_past_the_cap",
     "why": "a fourth recovery of one kind in 600 s (trip_recover.py's --session-trip-recover 3)"},
]


def build(measured: dict, commits: dict) -> dict:
    rows = []
    for static in ROWS:
        cases = {case: numbers for case, numbers in sorted(measured.items())
                 if any(case.startswith(prefix) for prefix in static["cases"])}
        row = {key: value for key, value in static.items() if key != "cases"}
        row.update(tree_branch=BRANCH, event=EVENTS[static["reason"]],
                   recover_ms={case: numbers["no_command_ms"] for case, numbers in cases.items()},
                   back_at_ready_ms={case: numbers["back_at_ready_ms"] for case, numbers in cases.items()},
                   bound_ms={case: numbers["bound_ms"] for case, numbers in cases.items()})
        if not cases or any(numbers["no_command_ms"] is None for numbers in cases.values()):
            row["status"] = "blocked"
            row["why"] += " (NO MEASUREMENT: the sim test did not record this kind)"
        rows.append(row)
    ends = []
    for static in NOT_AUTO:
        row = {"kind": static["kind"], "reason": static["reason"], "status": "not_auto_recoverable",
               "sim_test": static.get("sim_test") or TESTS + "test_a_fault_the_cell_must_not_clear_ends_the_run_with_its_reason",
               "why": static["why"]}
        if static["case"]:
            row["ended"] = {case: numbers for case, numbers in sorted(measured.items()) if case.startswith(static["case"])}
        ends.append(row)
    return {
        "schema": "robot_skills/uptime-recoveries/1",
        "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commits": commits,
        "source": "fault_census.json (f76c599): the arm faults by downtime; kind 1 (watchdog) was done in d6aae11",
        "cell": "pick_loop_agent sim cell (ur5e_robotiq kinematic, 500 hz control), N1 = planning every control period, "
                "N25 = 20 hz planning; each case measured once (the sim is deterministic)",
        "rows": rows,
        "not_auto_recoverable": ends,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--measured", required=True, type=Path)
    parser.add_argument("--commits", nargs="*", default=[], help="repo=sha")
    parser.add_argument("--out", type=Path, default=HERE / "recoveries.json")
    arguments = parser.parse_args(argv)
    commits = dict(item.split("=", 1) for item in arguments.commits)
    document = build(json.loads(arguments.measured.read_text()), commits)
    arguments.out.write_text(json.dumps(document, indent=1) + "\n")
    print(arguments.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
