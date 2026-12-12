"""A gate is credited to a slot only on that slot's own drives, and a slot's pass needs a caught must-fail control on
one of them. WHY (the roadmap coordinator, 2026-12-11): the pilot's seven-drive A3/A4 run, with its only control on J2
(a five-bar drive), was credited to the wrist slot `arm`."""

from robot_skills.tasks.acceptance import links
from robot_skills.tasks.acceptance.slot_credit import credit

WRIST = {"w1": 14, "w2": 15, "w3": 16}
FIVEBAR = {"j1": 11, "j2": 12, "c1": 13}
ALL = ["j1", "j2", "c1", "w1", "w2", "w3", "claw"]


def _evidence(measured, controls):
    return {"measured_drives": measured, "controls": controls}


def test_a_gate_that_did_not_measure_the_slots_drives_is_not_credited():
    status, evidence = credit("pass", _evidence(["j1", "j2", "c1"], {"J2": {"drives": ["j2"], "caught": True}}), WRIST)
    assert status == "not_run" and "w1" in evidence["reason"]


def test_a_pass_needs_a_caught_control_on_the_slots_own_drives():
    j2_only = _evidence(ALL, {"J2": {"drives": ["j2"], "caught": True}})
    assert credit("pass", j2_only, FIVEBAR)[0] == "pass"
    status, evidence = credit("pass", j2_only, WRIST)
    assert status == "not_run" and "control" in evidence["reason"]
    blind_w2 = _evidence(ALL, {"J2": {"drives": ["j2"], "caught": True}, "W2": {"drives": ["w2"], "caught": False}})
    assert credit("pass", blind_w2, WRIST)[0] == "not_run"
    caught_w2 = _evidence(ALL, {"W2": {"drives": ["w2"], "caught": True}})
    assert credit("pass", caught_w2, WRIST)[0] == "pass"


def test_a_measured_fail_on_the_slot_stays_a_fail_and_unknown_slots_are_untouched():
    assert credit("fail", _evidence(ALL, {}), WRIST)[0] == "fail"
    assert credit("pass", _evidence(["j2"], {}), {})[0] == "pass"  # the slot names no drives: nothing to judge
    assert credit("pass", {"controls": {}}, WRIST)[0] == "pass"  # the evidence names no drives (older drivers)


def test_the_pilot_run_applies_the_credit_rule_to_its_slot_children(tmp_path, monkeypatch):
    from robot_skills.tasks.acceptance.run import run_acceptance_test

    monkeypatch.setenv("ROBOT_ACCEPTANCE", str(tmp_path))
    monkeypatch.setattr(links, "drives_of", lambda parent, slot: {"arm": WRIST, "fivebar": FIVEBAR}.get(slot, {}))

    class Robot:
        acceptance_mode = "twin"

        def home(self):
            return True

        def calibrate(self):
            return True

        def execute_joint_trajectory(self, name, time_factor):
            return {"ok": True}

        def run_gate(self, gate_id):
            return {"status": "pass", "evidence": _evidence(ALL, {"J2": {"drives": ["j2"], "caught": True}})}

    result = run_acceptance_test(("bam_fb_pilot_nov_28_2026", "pick_cell"), robot=Robot(), save=False,
                                 only=("arm.A4", "fivebar.A4"))
    got = {g.id: g.status for g in result.gates if g.id in ("arm.A4", "fivebar.A4")}
    assert got == {"arm.A4": "not_run", "fivebar.A4": "pass"}
