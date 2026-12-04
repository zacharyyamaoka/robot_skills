"""The rig's fault kinds: the plant's words map to the reason Recover branches on, and Recover.xml logs every kind under
the event `fault_kinds.EVENTS` names (one name per kind, so the run's events say which fault cost how long)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from robot_skills.pick_loop import fault_kinds
from robot_skills.pick_loop.fault_kinds import (
    BOARD_MISSING_REPLY,
    BOARDS_SILENT,
    BUS_TIMEOUT,
    COLLISION,
    OFF_READY,
    OVER_TEMPERATURE,
    WATCHDOG,
    WRIST_TRACKING,
    reason_of,
)

RECOVER = Path(fault_kinds.__file__).resolve().parents[1] / "skills" / "trees" / "Recover.xml"

#: the live loop's own words (docs/uptime/fault_census.json `signature` / `start_trips_cross_cut`, the task's brief)
WORDS = [
    ("CAN 11 mode 11 fault 104; J1, J2 and C1 braked, CAN [14, 15, 16] braked with them", WATCHDOG),
    ("CAN 12 mode 11 fault 0; J2 and C1 braked, J1 left as it was", WATCHDOG),
    ("W1's error stepped -0.62 deg in one tick (over 0.45 + 0.10 for a reply 22.6 ms late), the board itself -0.31 deg "
     "away from its command: the wrist lost track", WRIST_TRACKING),
    ("W3's error stepped +1.92 deg in one tick (over 0.7 + 0.10 for a reply 16.0 ms late)", WRIST_TRACKING),
    ("W1 is +1.22 deg off its commanded position (over 1.2): the wrist lost track", WRIST_TRACKING),
    ("bus exchange failed (TimeoutError: ) after 0.151 s; a controlled stop: J2 and C1 held; each board alone after the "
     "hold: CAN 12 mode 10 fault 0 (a lost frame)", BUS_TIMEOUT),
    ("bus exchange failed (TimeoutError: ) after 0.234 s; J2 and C1 braked; each board alone after the hold: CAN 12 mode "
     "11 fault 0", BUS_TIMEOUT),
    ("held start: the hold exchange failed (TimeoutError: ): J1, J2 and C1 braked", BUS_TIMEOUT),
    ("REFUSED: the hand-off from arm-hold: off READY by {'C1': 7.89} deg (over 3 there)", OFF_READY),
    ("board temperature [60. 50.] degC at or above 60.0; a controlled stop", OVER_TEMPERATURE),
    ("J1 board temperature 61.0 degC at or above 60.0", OVER_TEMPERATURE),
    ("REFUSED: the one-bus layout puts CAN [14, 15, 16] on fdcanusb 0607623A with the five-bar, but CAN [14, 15, 16] did "
     "not answer there (CAN 14 silent, CAN 15 silent, CAN 16 silent); nothing was commanded.", BOARDS_SILENT),
    # run 145431 (2026-12-03 14:54Z, 385 s): the claw's reply 245 ms stale at the held start; braked though every arm
    # board answered alone (CODEX_145431_held_start.json `outcome`)
    ("CAN [17] did not reply; J2 and C1 braked, J1 left as it was, CAN [14, 15, 16] braked with them; each board alone "
     "after the hold: CAN 12 mode 10, CAN 13 mode 10, CAN 11 mode 10, CAN 14 mode 10 fault 104, CAN 15 mode 10, CAN 16 "
     "mode 10", BOARD_MISSING_REPLY),
    # C1's reply lost (the coordinator: every single-missing-reply trip was CAN 13), every board alive alone: held
    ("CAN [13] did not reply; a controlled stop: J2 and C1 held where they were, J1 left as it was (no brake); each "
     "board alone after the hold: CAN 12 mode 10, CAN 13 mode 10, CAN 11 mode 10 (a lost frame)", BOARD_MISSING_REPLY),
    # a missing reply whose probe finds a board in its timeout mode is still the missing reply first (the plant's cause)
    ("CAN [13] did not reply; J2 and C1 braked, J1 left as it was; each board alone after the hold: CAN 12 mode 11 "
     "fault 0, CAN 13 silent, CAN 11 mode 10", BOARD_MISSING_REPLY),
    # the collision controller's words (bam_ws 790d6139e, collision_follow.py:105 collision_message), plain and as the held
    # PlantTrip (arm_plant.py:1157), on every judged joint
    *[(fault_kinds.COLLISION_WORDS.format(joint=joint, residual=residual, line=line, dwell_ms=12), COLLISION)
      for joint, residual, line in (("J2", 4.21, 3.6), ("C1", -5.0, 4.2), ("W1", 0.93, 0.7), ("W2", -0.61, 0.55),
                                    ("W3", 0.7, 0.6))],
    ("collision on C1: residual -5.03 N·m over 4.20 N·m for 40 ms; gravity follow: every arm drive follows gravity (J1 "
     "held where measured) until clear_collision", COLLISION),
]


@pytest.mark.parametrize(("words", "reason"), WORDS)
def test_the_plants_words_name_the_reason(words, reason):
    assert reason_of(words) == reason


def test_the_expected_collision_words_are_one_constant():
    """The plant's words for a collision live in ONE constant (fault_kinds.COLLISION_WORDS), the controller's own
    (collision_follow.py:105); the signature reads them and the event is collision_released_readied."""
    words = fault_kinds.COLLISION_WORDS.format(joint="C1", residual=4.567, line=4.2, dwell_ms=10)
    assert words == "collision on C1: residual +4.57 N·m over 4.20 N·m for 10 ms; gravity follow"
    assert reason_of(words) == COLLISION and reason_of(words + fault_kinds.COLLISION_HELD) == COLLISION
    assert fault_kinds.EVENTS[COLLISION] == "collision_released_readied"


def test_a_collision_only_logged_or_on_an_unjudged_joint_is_no_fault():
    """With collision follow off the controller logs the same words ending "logged only (collision follow off)": the arm
    was never put in follow, so it is no stop. J1 is never judged; a mention of the detector is no collision."""
    logged = "collision on J2: residual +4.21 N·m over 3.60 N·m for 12 ms; logged only (collision follow off)"
    assert reason_of(logged) is None
    assert reason_of("collision on J1: residual +9.00 N·m over 3.60 N·m for 12 ms; gravity follow") is None
    assert reason_of("collision detector armed on J2, C1, W1, W2, W3") is None
    assert reason_of("the arm: collision on J2: residual +4.21 N·m over 3.60 N·m for 12 ms; gravity follow") is None


def test_words_of_no_kind_name_none():
    assert reason_of("scripted trip in period 12") is None
    assert reason_of("") is None
    # the held start's own refusal at open (fivebar_plant.py:1237) is not a trip of a running loop
    assert reason_of("REFUSED: held start: CAN [13] did not answer the first query; nothing was commanded") is None


def test_missing_reply_words_name_the_boards():
    assert fault_kinds.missing_boards("CAN [17] did not reply; J2 and C1 braked") == (17,)
    assert fault_kinds.missing_boards("CAN [13, 17] did not reply; J2 and C1 braked") == (13, 17)
    assert fault_kinds.missing_boards("bus exchange failed (TimeoutError: ) after 0.151 s") == ()


def _kinds_logged() -> dict:
    """Recover.xml's LogItsKind: FaultIs reason -> the RecordRecovery event beside it."""
    root = ET.parse(RECOVER).getroot()
    log = next(node for node in root.iter("Fallback") if node.get("name") == "LogItsKind")
    logged = {}
    for branch in log:
        # a kind may mark more after its event (collision sets {collided}); the first two are the match and the event
        fault_is, record, *after = list(branch)
        assert all(node.tag == "SetBlackboard" for node in after), ET.tostring(branch)
        assert fault_is.tag == "FaultIs" and record.tag == "RecordRecovery", ET.tostring(branch)
        assert fault_is.get("fault") == record.get("fault") == "{cleared_fault}"
        logged[fault_is.get("reason")] = record.get("event")
    return logged


def test_recover_logs_every_kind_under_its_own_event():
    logged = _kinds_logged()
    assert logged == fault_kinds.EVENTS
    assert len(set(logged.values())) == len(logged), "two kinds share one event name"


def test_recover_clears_every_latched_kind_first_and_never_waits_on_one():
    root = ET.parse(RECOVER).getroot()
    first = next(node for node in root.iter("FaultIs") if node.get("name") == "IsALatchedStop")
    wait = next(node for node in root.iter("Sequence") if node.get("name") == "WaitThenClear")
    guard = next(wait.iter("FaultIs"))
    kinds = set(fault_kinds.EVENTS)
    assert set(first.get("reason").split(",")) == kinds
    assert set(guard.get("reason").split(",")) == kinds


def test_after_a_collision_recover_goes_to_ready_before_it_places():
    """Zach, 2026-12-03: after a collision "the arm auto recovery behaviour tree should then make it return back to the
    ready position"; a held object's place path may run into the same obstacle, so READY comes first and the place is
    from READY. Every other kind keeps its order (SettleTheHand, then ReadyFromHere)."""
    root = ET.parse(RECOVER).getroot()
    steps = [node.get("name") for node in next(node for node in root.iter("Sequence") if node.get("name") == "RecoverSteps")]
    assert steps.index("ReadyFirstAfterACollision") < steps.index("SettleTheHand") < steps.index("ReadyUnlessThere")
    log = next(node for node in root.iter("Sequence") if node.get("name") == "LogCollision")
    marks = [node for node in log if node.tag == "SetBlackboard"]
    assert [(node.get("output_key"), node.get("value")) for node in marks] == [("collided", "{always_true}")]


def test_a_held_stop_of_the_deployment_bus_is_its_own_latched_kind():
    """The pilot deployment's HardwareInterface (bam_rack_twin fivebar_backend) holds the arm after any stock-bus trip and
    refuses every write ("close and hand it back"): the pose guard's belt clearance, a runaway ceiling. That is a latched
    stop Recover must ask the cell to clear FIRST; waited on, writes are never taken again (the five-bar's pick20 cell,
    2026-12-04: 15,296 refused writes after one belt-guard trip)."""
    words = ("BackendTripped: the stock bus tripped: the claw 39.7 mm over the belt (under 40); "
             "J1/J2/C1 hold where they were")
    held = "BackendTripped: the stock bus holds the arm after a trip (the claw 39.7 mm over the belt (under 40)): close and hand it back"
    assert fault_kinds.reason_of(words) == fault_kinds.HELD_STOP
    assert fault_kinds.reason_of(held) == fault_kinds.HELD_STOP
    assert fault_kinds.EVENTS[fault_kinds.HELD_STOP] == "held_stop_retaken"
    # a held stop whose words name a known cause stays that cause
    assert fault_kinds.reason_of("the stock bus tripped: W2's error stepped 4.1 deg in one tick") == fault_kinds.WRIST_TRACKING
