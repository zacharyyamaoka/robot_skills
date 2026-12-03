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
]


@pytest.mark.parametrize(("words", "reason"), WORDS)
def test_the_plants_words_name_the_reason(words, reason):
    assert reason_of(words) == reason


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
        fault_is, record = list(branch)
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
