"""The hand-off between the two loops (pick_loop/bt_handoff.py), tested without a tree, a cell or a thread.

WHY (Zach, 2026-12-02, ruling R18: "the planning thing should actually be in ... the planning loop ... higher up on
the stack, and it may not be running at 100 hertz"; contract TWO_LOOPS.md 3.2): down and up are two latest-value
records, each replaced whole, each with one writing thread. The planning loop reads ONE up record per tick and
publishes ONE down record; the control loop publishes up and takes down. The sim and the rig use the same object.

Pinned here:
- `down_key` is the one name rule for a handed-down port on the control blackboard;
- `Handoff`: one snapshot per planning tick, requests staged in a tick go out in that tick's down record and nothing
  else does, the newest ExecuteGraspMotion request wins, one request per one-shot subtree, ids are fresh per tick,
  answers are read from the snapshot by subtree and id, and both records are frozen values replaced whole;
- `CameraProxy`: a trigger stages `down.camera_trigger`; `poll` returns each frame of `up.photos` once;
- `UpClock`: the planning tree's clock is the stamp of the up record it read, never the wall.
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import pytest

from robot_skills.pick_loop import bt_handoff
from robot_skills.pick_loop.bt_handoff import CameraProxy, Handoff, UpClock, down_key
from robot_skills.pick_loop.bt_types import (
    Answer,
    Executing,
    HandedDown,
    JtcStatus,
    LoopFault,
    PhotoRequest,
    ReportedUp,
    Request,
    SubmitAnswer,
)


def jtc(stamp_s: float = 1.0) -> JtcStatus:
    return JtcStatus(status="done", clock_s=0.5, active="hold", time_remaining_s=0.0, pending=None, dt_s=0.002,
                     stamp_s=stamp_s)


class Frame:
    def __init__(self, tag: str, frame_stamp_s: float) -> None:
        self.tag, self.frame_stamp_s = tag, frame_stamp_s


def up(period: int = 1, stamp_s: float = 1.0, *, answers=None, photos=(), faults=()) -> ReportedUp:
    return ReportedUp(period=period, stamp_s=stamp_s, state=None, grasp_status=None, jtc=jtc(stamp_s),
                      executing=Executing(), outcome=None, attempt=None,
                      answers=MappingProxyType(dict(answers or {})), faults=tuple(faults), writes_refused=False,
                      stop_requested=False, stop_reason="", photos=tuple(photos), planning_stalled=False)


def test_down_key_is_the_one_name_rule_for_a_handed_down_port():
    assert down_key("ExecuteGraspMotion", "plan") == "ExecuteGraspMotion_plan"
    assert down_key("SubmitMotion", "from_rest") == "SubmitMotion_from_rest"
    # the ports the control loop publishes itself keep their names on both blackboards
    assert set(bt_handoff.CONTROL_PORTS) == {"jtc", "state", "grasp_status", "executing", "outcome", "attempt",
                                             "submission"}
    assert bt_handoff.ADDRESSED == ("ExecuteGraspMotion", "SubmitMotion", "TurnBack", "CancelQueuedPick", "SettleHand")
    assert bt_handoff.ONE_SHOTS == bt_handoff.ADDRESSED[1:]


def test_the_records_are_frozen_values():
    request = Request("TurnBack", "TurnBack-3-1", {"motion": None})
    assert isinstance(request.inputs, MappingProxyType)
    with pytest.raises(TypeError):
        request.inputs["motion"] = 1  # the inputs cannot be changed after the request is staged
    for value in (request, up(), Answer("TurnBack", "TurnBack-3-1", "SUCCESS", 7), SubmitAnswer(True, ""),
                  LoopFault("write_refused", "trip", "", 1.0, "control-1")):
        assert dataclasses.is_dataclass(value)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, dataclasses.fields(value)[0].name, None)
    assert SubmitAnswer.of(SubmitAnswer(False, "in_the_past", "late", 1.5, "")) == SubmitAnswer(
        False, "in_the_past", "late", 1.5, "")

    class Submission:  # the controller's own answer, read by attribute
        accepted, reason, detail, at_s, replaced = True, "", "starts on the next tick", None, "pick-1"

    assert SubmitAnswer.of(Submission()) == SubmitAnswer(True, "", "starts on the next tick", None, "pick-1")
    assert SubmitAnswer.of(None) is None


def test_a_record_copies_the_containers_it_is_given_so_its_writer_s_later_changes_never_show_through():
    """TWO_LOOPS 3.1: the records are frozen and the values inside them immutable. The control period keeps its
    answers in a dict whose entries it replaces (3.3) while the planning tick reads the up record on another thread;
    a record holding the writer's own dict or list would change under its reader mid-tick, a torn read across threads
    that breaks "one snapshot per planning tick" (checker defect 2 of the stage-1 fix). A read-only view over the
    writer's live dict is still that dict, so it is copied too. The same holds for the down record and a request."""
    older = Answer("TurnBack", "TurnBack-3-1", "SUCCESS", 7)
    newer = Answer("TurnBack", "TurnBack-4-1", "FAILURE", 8)
    trip = LoopFault("write_refused", "trip", "", 1.0, "control-1")
    frame = Frame("snapshot-400", 0.42)
    plain, behind_a_view = {"TurnBack": older}, {"TurnBack": older}
    for answers, given in ((plain, plain), (behind_a_view, MappingProxyType(behind_a_view))):
        faults, photos = [trip], [frame]
        record = ReportedUp(period=1, stamp_s=1.0, state=None, grasp_status=None, jtc=jtc(), executing=Executing(),
                            outcome=None, attempt=None, answers=given, faults=faults, writes_refused=False,
                            stop_requested=False, stop_reason="", photos=photos, planning_stalled=False)
        answers["TurnBack"] = newer  # the control period moves on: a newer request of the subtree ran
        answers["SubmitMotion"] = Answer("SubmitMotion", "SubmitMotion-4-1", "SUCCESS", 8)
        faults.append(LoopFault("write_refused", "trip", "", 1.1, "control-2"))
        photos.append(Frame("snapshot-500", 0.52))
        assert dict(record.answers) == {"TurnBack": older}, type(given).__name__
        assert record.faults == (trip,) and record.photos == (frame,), type(given).__name__
        assert isinstance(record.answers, MappingProxyType)
        with pytest.raises(TypeError):
            record.answers["TurnBack"] = newer
    one_shots, cleared = [Request("TurnBack", "TurnBack-3-1", {"motion": "ready"})], ["control-1"]
    down = HandedDown(stamp_s=1.0, tick=3, execute=None, one_shots=one_shots, stopping=False, camera_trigger=None,
                      cleared_faults=cleared)
    first = one_shots[0]
    one_shots.append(Request("SubmitMotion", "SubmitMotion-3-1", {"motion": "ready"}))
    cleared.append("control-2")
    assert down.one_shots == (first,) and down.cleared_faults == ("control-1",)
    inputs = {"motion": "ready"}
    request = Request("TurnBack", "TurnBack-3-1", MappingProxyType(inputs))
    inputs["motion"] = "somewhere else"
    assert request.inputs["motion"] == "ready", "a request's inputs are what was staged, whatever the stager does next"


def test_one_snapshot_per_planning_tick_and_one_down_record_per_tick():
    handoff = Handoff()
    assert handoff.up is None and handoff.down is None and handoff.take_down() is None
    first = up(period=4, stamp_s=0.008)
    handoff.publish_up(first)
    handoff.begin(handoff.up)
    assert handoff.snapshot is first and handoff.tick == 1
    handoff.publish_up(up(period=5, stamp_s=0.010))  # the control loop moves on inside the planning tick
    assert handoff.snapshot is first, "every key and answer of one planning tick comes from one up record"
    execute = Request("ExecuteGraspMotion", "b-1", {"plan": "b1", "stopping": False, "decision_lead_ticks": 1})
    newer = Request("ExecuteGraspMotion", "b-2", {"plan": "b2", "stopping": False, "decision_lead_ticks": 1})
    turn = Request("TurnBack", handoff.fresh_id("TurnBack"), {"motion": "ready"})
    cancel = Request("CancelQueuedPick", handoff.fresh_id("CancelQueuedPick"), {"plan": "b1"})
    for request in (execute, cancel, turn, newer):
        handoff.stage(request)
    handoff.stage_trigger(PhotoRequest("snapshot-8", 0.008))
    down = handoff.publish_down(stopping=True, cleared_faults=("control-1",))
    assert isinstance(down, HandedDown) and handoff.down is down and handoff.take_down() is down
    assert (down.stamp_s, down.tick) == (0.008, 1)  # the stamp of the up record this tick read: the heartbeat
    assert down.execute is newer, "latest id wins, as in the unsplit tree when {plan} changes"
    assert [request.subtree for request in down.one_shots] == ["TurnBack", "CancelQueuedPick"]  # ADDRESSED order
    assert down.stopping is True and down.camera_trigger == PhotoRequest("snapshot-8", 0.008)
    assert down.cleared_faults == ("control-1",)
    # the next tick starts empty: nothing staged before it is handed down again unless it is staged again
    handoff.begin(handoff.up)
    assert handoff.tick == 2 and handoff.snapshot.period == 5
    again = handoff.publish_down(stopping=False)
    assert again.execute is None and again.one_shots == () and again.camera_trigger is None
    assert again.cleared_faults == () and again.stamp_s == 0.010 and handoff.down is again


def test_one_request_per_one_shot_subtree_and_ids_are_fresh_per_tick():
    handoff = Handoff()
    handoff.begin(up(period=1))
    first, second = handoff.fresh_id("SubmitMotion"), handoff.fresh_id("SubmitMotion")
    assert first == "SubmitMotion-1-1" and second == "SubmitMotion-1-2"
    handoff.stage(Request("SubmitMotion", first, {"motion": "a"}))
    handoff.stage(Request("SubmitMotion", second, {"motion": "b"}))
    assert [request.id for request in handoff.publish_down(stopping=False).one_shots] == [second]
    handoff.begin(up(period=2))
    assert handoff.fresh_id("SubmitMotion") == "SubmitMotion-2-1"
    with pytest.raises(ValueError, match="Nowhere"):
        handoff.stage(Request("Nowhere", "x", {}))


def test_answers_are_read_from_the_snapshot_by_subtree_and_id():
    handoff = Handoff()
    answered = Answer("TurnBack", "TurnBack-1-1", "FAILURE", 9, SubmitAnswer(False, "in_the_past"))
    handoff.begin(up(answers={"TurnBack": answered, "ExecuteGraspMotion": Answer("ExecuteGraspMotion", "b-1",
                                                                                  "SUCCESS", 9)}))
    assert handoff.answer("TurnBack", "TurnBack-1-1") is answered
    assert handoff.answer("TurnBack", "TurnBack-1-2") is None, "an answer for another request id is not this one's"
    assert handoff.answer("SubmitMotion", "SubmitMotion-1-1") is None
    assert handoff.answer("ExecuteGraspMotion", "b-1").status == "SUCCESS"
    assert Handoff().answer("TurnBack", "TurnBack-1-1") is None  # no tick begun: no answer


def test_the_camera_proxy_stages_the_trigger_and_returns_each_frame_once():
    handoff = Handoff()
    camera = CameraProxy(handoff)
    handoff.begin(up(photos=()))
    assert camera.poll() == []
    camera.trigger(0.5, "snapshot-500")
    assert handoff.publish_down(stopping=False).camera_trigger == PhotoRequest("snapshot-500", 0.5)
    old, new = Frame("snapshot-400", 0.42), Frame("snapshot-500", 0.52)
    handoff.begin(up(photos=(old,)))
    assert camera.poll() == [old]
    assert camera.poll() == [], "a frame is returned once, however often the same snapshot is polled"
    handoff.begin(up(photos=(old, new)))
    assert camera.poll() == [new]
    camera.service(1.0)  # the loop's part of a camera: nothing on the planning side


def test_the_up_clock_is_the_stamp_of_the_up_record_the_tick_read():
    handoff = Handoff()
    clock = UpClock(handoff)
    assert clock.now_s() == 0.0
    handoff.publish_up(up(stamp_s=2.5))
    assert clock.now_s() == 2.5  # before a tick begins: the newest record
    handoff.begin(handoff.up)
    handoff.publish_up(up(stamp_s=2.502))
    assert clock.now_s() == 2.5, "inside a planning tick the clock is the snapshot's stamp"
