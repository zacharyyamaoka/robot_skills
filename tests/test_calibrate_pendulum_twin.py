"""Calibrating the CAN 11 pendulum recovers HIDDEN values, and the description's nominal values fail the same check.

Run by the command in tests/test_commission_trace.py (docs/commission-pendulum.md).

On each seeded twin copy (examples/commission_pendulum_twin.py: the rack twin of record with its encoder zero, gravity load and
Coulomb and viscous friction moved to hidden values, each outside its own tolerance of nominal) the bring-up's home and
calibrate steps run through the copy's door only, and what they write to the calibration record is compared with the hidden
values under sim2real's sysid tolerances (sysid/acceptance.json, pendulum_can11; the same gate commissioning_agent's ruler v2
scores): gravity moment 2 %, Coulomb friction 10 %, viscous friction 20 %, the zero 0.1 deg.

WHY the nominal check (vault Settings/Memory/feedback_independent_oracle.md, sysid's rule "every gated parameter's nominal value
must fail its own tolerance"): a calibration that wrote the description down would pass a check the nominal also passes.
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[0] / "examples" / "commission_pendulum_twin.py"
SEEDS = (10, 11, 12, 13, 14, 15)
TOLERANCE = {"gravity_moment": 0.02, "coulomb_friction": 0.10, "viscous_friction": 0.20}   # relative, sim2real sysid
ZERO_GATE_DEG = 0.1
CAP_NM = 3.0


def example():
    spec = importlib.util.spec_from_file_location("commission_pendulum_twin", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside(values: dict[str, float], hidden: dict[str, float], joint: str) -> list[str]:
    """The names whose value is outside its tolerance of the hidden one (empty: every value passes)."""
    return [name for name, tol in TOLERANCE.items()
            if abs(values[name] - hidden[f"{joint}.{name}"]) > tol * abs(hidden[f"{joint}.{name}"])]


# ------------------------------------------------------------------------------------------------ pure, no twin


def test_the_sweep_plan_stays_under_the_cap_and_is_the_same_every_time():
    from robot_skills.skills.calibrate.pendulum import CalibratePendulum

    plan = CalibratePendulum()
    one = plan("can11_hinge", zero_offset_rad=0.3, period_s=0.01, start_rad=0.1)
    two = plan("can11_hinge", zero_offset_rad=0.3, period_s=0.01, start_rad=0.1)
    assert json.dumps(one.to_dict(), sort_keys=True) == json.dumps(two.to_dict(), sort_keys=True)
    assert plan.max_effort_nm <= CAP_NM
    assert min(plan.speeds_rad_s) >= 0.5          # above the drive's Stribeck dip
    assert len(plan.speeds_rad_s) >= 2            # two speeds or more tell Coulomb from viscous
    with pytest.raises(ValueError, match="two speeds"):
        CalibratePendulum(speeds_rad_s=(0.8,))


def test_the_tape_is_in_the_board_frame_and_its_feed_forward_is_capped():
    import numpy as np

    from robot_skills.skills.calibrate.pendulum import CalibratePendulum

    plan = CalibratePendulum(gravity_feedforward_nm=9.0)
    tape = plan.tape("can11_hinge", -0.2, 0.2, 0.6, 0.01, zero_offset_rad=0.5)
    assert tape.positions[0, 0] == pytest.approx(-0.2 - 0.5) and tape.positions[-1, 0] == pytest.approx(0.2 - 0.5)
    assert np.max(np.abs(tape.feedforward_effort)) <= CAP_NM + 1e-12
    assert np.max(tape.max_effort) <= CAP_NM


def test_the_verify_plan_holds_and_tracks_within_the_cap():
    from robot_skills.skills.calibrate.pendulum_verify import VerifyPendulum

    verify = VerifyPendulum()
    sequence = verify("can11_hinge", zero_offset_rad=0.3, gravity_nm=4.66, period_s=0.01, start_rad=0.0)
    assert sequence.primitives
    assert all(abs(t) <= 15.0 for t in verify.targets_deg)    # the cap holds gravity up to +-15 deg
    with pytest.raises(ValueError):
        VerifyPendulum(targets_deg=(30.0,))


# ------------------------------------------------------------------------------------------------ the twin


def calibrate_copy(seed: int) -> dict:
    """Home and calibrate one twin copy through its door; the values its records hold, and the hidden ones."""
    from sim2real import unit_record as u

    from robot_skills.tasks.commission import home_unit, identify_unit

    ex = example()
    twin = ex.TwinPendulum(seed)
    try:
        homed = home_unit(twin)
        identified = identify_unit(twin)
        state = u.read_state(twin.calibration_folder, twin.unit, twin.description_hash, now=twin.now(), boot_id_now=twin.boot_id)
        hidden = twin.true_values()
        values = ({name: state.calibration_record.values[f"{ex.JOINT}.{name}"].value for name in TOLERANCE}
                  if state.calibrated else None)
        zero_err = (math.degrees(abs(ex.wrap(state.homed_record.joints[0].zero_offset_rad - hidden[f"{ex.JOINT}.encoder_zero_offset"])))
                    if state.homed else None)
        return {"seed": seed, "homed": list(homed), "identified": list(identified), "values": values, "hidden": hidden,
                "nominal": {name: twin.description["params"][f"{ex.JOINT}.{name}"] for name in TOLERANCE}, "zero_err_deg": zero_err,
                "extra_keys": sorted(set(state.calibration_record.values) - set(twin.description["params"])) if state.calibrated else None,
                "effort_breaches": twin.effort_breaches, "joint": ex.JOINT}
    finally:
        twin.close()


@pytest.fixture(scope="module")
def copies():
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(calibrate_copy, SEEDS))


def test_every_copy_is_homed_within_the_gate_of_its_hidden_zero(copies):
    for copy in copies:
        assert copy["homed"][0] is True, copy["homed"]
        assert copy["zero_err_deg"] <= ZERO_GATE_DEG, copy


def test_every_copy_is_calibrated_within_tolerance_of_its_hidden_values(copies):
    for copy in copies:
        assert copy["identified"][0] is True, copy["identified"]
        assert copy["values"] is not None
        assert outside(copy["values"], copy["hidden"], copy["joint"]) == [], (copy["seed"], copy["values"], copy["hidden"])
        assert copy["extra_keys"] == []       # only names the description has
        assert copy["effort_breaches"] == 0


def test_the_nominal_values_fail_the_same_check_on_every_copy(copies):
    for copy in copies:
        assert outside(copy["nominal"], copy["hidden"], copy["joint"]) == list(TOLERANCE), copy["seed"]
