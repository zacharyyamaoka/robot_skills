"""The rig's arm faults Recover tells apart: the reason a refused write carries, the plant's words that mean it, and the
event Recover logs when it has recovered from it.

A cell's `hw.write` answers a refusal (`bt_loop.WriteRefusal`) whose `reason` becomes the LoopFault's reason; Recover's
`FaultIs` branches on it (Recover.xml, "ClearThenHold"). The rig's cell turns the plant's words (a `PlantTrip`'s text)
into a reason with `reason_of`; a sim cell names the reason itself.

WHY these and in this order (robot_skills docs/uptime/fault_census.json, commit f76c599, 24 h: 15.8 % uptime, each
arm trip ending the session at 10-20 min a restart): the arm faults ranked by downtime. Each is a stop the plant holds
(or brakes) and LATCHES: it refuses every write until the cell acts (resets, re-takes, cools, re-readies), so Recover
asks the cell to clear it FIRST and only then waits for the arm held and writes taken (the watchdog's order, Recover.xml).
boards_silent_at_start came last (the coordinator, 2026-12-03, lowest priority): a start refused with nothing commanded.
board_missing_reply after it (run 145431, 385 s: the claw's reply stale at the held start, the arm braked; the
coordinator's OWNERSHIP_1203.md: every other single-missing-reply trip was CAN 13, C1, suspected its connector).
collision after them (Zach, 2026-12-03: "make sure our collision detection controller is always running now as part of
our standard control loop. IF it detects collision it should go into gravity compensation mode. and then eventually the
arm auto recovery behaviour tree should then make it return back to the ready position"): not a census kind but a
latched stop all the same; the controller is the "Collision detection in control loop" session's (bam_rack_twin).

Every reason has its own event name, so the run's events say which fault cost how long (`no_command_s`: Zach,
2026-12-03, Daily Note "Add auto recovery": "Its important to just log it as an even in this case basically").
"""

from __future__ import annotations

import re

#: a board's command watchdog latched (moteus mode 11, "timeout"): it refuses every write until one stop resets it
WATCHDOG = "watchdog"
#: the wrist lost track (an error step in one tick, or over 1.2 deg off its command): a controlled stop, every drive
#: held where it was measured, until the recovery takes the hold over
WRIST_TRACKING = "wrist_tracking"
#: a bus exchange failed (TimeoutError): every board answering alone is a lost frame (held); a board timed out,
#: silent or faulted brakes. Writes refused until the bus answers and the cell re-takes the boards
BUS_TIMEOUT = "bus_timeout"
#: the hand-off from arm-hold found the held arm off READY by over 3 deg (a sag after bus lapses)
OFF_READY = "off_ready"
#: a board at or above 60 degC: a controlled stop; the arm holds and cools until under the resume line
OVER_TEMPERATURE = "over_temperature"
#: at open, the wrist's boards did not answer on the one bus (nothing commanded): the session takes no write until
#: RobotDx's reset ladder (io-diagnostics `recover --owner-pid`) has brought them back
BOARDS_SILENT = "boards_silent_at_start"
#: one board's reply missing from an exchange the others answered (the plant's lost-reply rule did not tolerate it: two in
#: a row, or its freshest reply over 100 ms old). The plant holds when every board then answers alone (a lost frame) and
#: brakes otherwise; writes refused until the cell re-takes the boards (STOP + hold where measured). Not a bus timeout:
#: the bus answers, so nothing is waited for. The same board again and again is its connector, not a lost frame
BOARD_MISSING_REPLY = "board_missing_reply"
#: the collision controller (always on in the control loop) saw a joint's torque residual over its threshold for its
#: dwell: the plant LATCHES gravity follow (kp 0 + gravity feed-forward + kd; Zach's standing ruling 2026-11-30: never
#: hold while pushing, never limp) and refuses every write until the cell clears it. The plant's `clear_collision`
#: refuses "collision: arm still moving" while any drive is over 0.02 rad/s or a residual was over its contact line in
#: the last 0.5 s; then it holds stiff at the MEASURED pose and resets the watch. `await_clear` waits 15 s at most, then
#: its refusal stands and the run ends (arm_plant.py:1223, collision_follow.py:81-85, 285)
COLLISION = "collision"
#: any other held stop of the pilot deployment's stock bus (bam_rack_twin hardware/fivebar_backend.py: after a trip the backend
#: holds the arm and refuses every write, "close and hand it back"; the pose guard's belt clearance, a runaway ceiling): latched
#: until the cell resets it (the five-bar's pick20 cell closes and reopens the deployment's HardwareInterface where the arm stopped,
#: the backend's own take-over at open). Matched LAST, so a held stop whose words name a known cause keeps that cause
HELD_STOP = "held_stop"

#: the plant's words for a collision (`str.format` with joint, residual, line, dwell_ms), the one place they are written
#: here: bam_ws origin/main 790d6139e, bam_rack_twin hardware/collision_follow.py:105 `collision_message` (the controller,
#: the "Collision detection in control loop" session). The joint is one of COLLISION_JOINTS (J1 is never judged). The held
#: PlantTrip appends COLLISION_HELD (arm_plant.py:1157). With follow off the same words end "logged only (collision follow
#: off)": a log line, not a fault, so SIGNATURES must not read it
COLLISION_WORDS = "collision on {joint}: residual {residual:+.2f} N·m over {line:.2f} N·m for {dwell_ms:.0f} ms; gravity follow"
COLLISION_HELD = ": every arm drive follows gravity (J1 held where measured) until clear_collision"
COLLISION_JOINTS = ("J2", "C1", "W1", "W2", "W3")

#: reason -> the event Recover's RecordRecovery writes on the loop lane once it is recovered (Recover.xml names the same;
#: tests/test_fault_kinds.py checks the two agree)
EVENTS = {
    WATCHDOG: "watchdog_reset",
    WRIST_TRACKING: "wrist_trip_retaken",
    BUS_TIMEOUT: "bus_trip_retaken",
    OFF_READY: "off_ready_reready",
    OVER_TEMPERATURE: "over_temperature_cooled",
    BOARDS_SILENT: "boards_silent_reset",
    BOARD_MISSING_REPLY: "missing_reply_retaken",
    COLLISION: "collision_released_readied",
    HELD_STOP: "held_stop_retaken",
}

#: reason -> the plant's words, as the live loop writes them (fault_census.json `signature`; the live runtime's
#: hardware/ files at armhold-c4f6d30ef, file:line in each comment). Checked in this order: a bus failure's words name
#: the boards' modes after the probe ("mode 11"), so bus is matched before the watchdog.
SIGNATURES = (
    # COLLISION_WORDS (collision_follow.py:105): starts with a judged joint's residual AND says it follows gravity; the
    # log-only form ("; logged only (collision follow off)") is not a stop
    (COLLISION, re.compile(r"^collision on (J2|C1|W1|W2|W3): residual .*; gravity follow")),
    # fivebar_plant.py:2267 (`what`), raised by _lost_exchange (2918-2972); the held start's own (fivebar_plant.py:1353)
    (BUS_TIMEOUT, re.compile(r"bus exchange failed \(TimeoutError|held start: the hold exchange failed \(TimeoutError")),
    # fivebar_plant.py:2643-2646 (_judge: a board missing after _tolerate, 2716) -> _lost_exchange (2918); wrist_plant.py:436-438.
    # Before the watchdog: the words go on with the probe's modes ("CAN 12 mode 11 fault 0"), the missing reply is the cause.
    # Never the held start's own refusal at open ("did not answer the first query", 1237) nor "did not reply to the hold"
    (BOARD_MISSING_REPLY, re.compile(r"CAN \[[\d, ]+\] did not reply(?! to)")),
    # fivebar_plant.py:2648-2653 (_judge: mode in MODE_FAULT / MODE_TIMEOUT -> PlantTrip)
    (WATCHDOG, re.compile(r"CAN \d+ mode 11 fault \d+")),
    # full_arm.py:967 (the error rule) and 979 (the step rule)
    (WRIST_TRACKING, re.compile(r"(W\d's error stepped [+-]?[\d.]+ deg in one tick)|(W\d is [+-]?[\d.]+ deg off its "
                                r"commanded position .*the wrist lost track)")),
    # repick.py:10981 (RealRefused) over full_arm_homed.py:971,975
    (OFF_READY, re.compile(r"the hand-off from arm-hold: off READY by")),
    # fivebar_plant.py:2790 (J1) and 2806 (J2 / C1)
    (OVER_TEMPERATURE, re.compile(r"board temperature .* degC at or above")),
    # fivebar_plant.py:1833 (_check_layout: a rider queried alone at open did not answer; run 143136, 235 s)
    (BOARDS_SILENT, re.compile(r"the one-bus layout puts CAN \[[\d, ]+\] on fdcanusb .* did not answer there")),
    # fivebar_backend.py:726 (write after a trip) and fullarm_tview_home.py:940 (the trip itself, "the stock bus tripped: ...")
    (HELD_STOP, re.compile(r"the stock bus (tripped|holds the arm after a trip)")),
)


_MISSING = re.compile(r"CAN \[([\d, ]+)\] did not reply(?! to)")


def missing_boards(words: str) -> tuple[int, ...]:
    """The CAN ids a missing-reply trip's `words` name ("CAN [13, 17] did not reply; ..." -> (13, 17)); () for others."""
    match = _MISSING.search(str(words))
    return tuple(int(can_id) for can_id in match.group(1).split(",")) if match else ()


def reason_of(words: str) -> str | None:
    """The fault reason the plant's `words` mean, or None when they are none of these (the cell names its own)."""
    for reason, pattern in SIGNATURES:
        if pattern.search(str(words)):
            return reason
    return None


__all__ = ["BOARDS_SILENT", "BOARD_MISSING_REPLY", "BUS_TIMEOUT", "COLLISION", "COLLISION_HELD", "COLLISION_JOINTS", "COLLISION_WORDS", "EVENTS", "HELD_STOP", "OFF_READY", "OVER_TEMPERATURE", "SIGNATURES",
           "WATCHDOG", "WRIST_TRACKING", "missing_boards", "reason_of"]
