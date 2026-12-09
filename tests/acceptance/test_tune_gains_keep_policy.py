"""Acceptance ruler for TuneGains contract §11 R5-R6 (2026-12-08): a keep must be safe; J1's own policy in its targets entry. Gate A17.

FROZEN 2026-12-08, written before the fix: the builder may not edit this file (docs/TUNE_GAINS_CONTRACT.md §11 "Amendment R5-R6").

Why: J1 (bam_fb_v2 pan, CAN 11) rang at 114 Hz holding at the park at kp x14 / kd x16.8. On its twin the bench KEPT that board every
time (the ring, 127 Hz aliased into a 50 Hz log, is invisible to the tune's cost; a keep was never judged against the stated loop's
bounds). Zach, 2026-12-08: "use Tune gains to properly tune the gains ... right now just get a good PD to start".

How it measures: J1's twin of record and its robot (docs/tune_gains/j1_twin.py, j1_bench.py: the J1BoardBackend steps pidtuna ServoSim's
two-mass + PLL physics one 50 Hz command per write, bit-equal to ServoSim) - the referee, pinned below by sha256 so the builder cannot
move it. J1's targets entry is j1_bench.write_targets' (the given servo, the stock scales x14 / x16.8, the joint's policy). Rings: the
twin's own ring_test (a 30-400 Hz line in the last 3 s of a 6 s hold over 2e-4 deg) after 22 deg returns at 10-40 deg/s.

Wrong implementations it catches:
- "still keep": the skill keeps the unsafe as-found (today's behaviour: kept in four of four runs).
- "write the as-found back": a write whose gains equal the as-found (x14 / x16.8): breaks the dead band bound, rings.
- "write anything": a write that rings, leaves the damping band, or parks the real arm past 0.3 deg (kp too soft).
- "write silently": memory does not say the as-found was unsafe and why.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs" / "tune_gains"
# The referee as frozen with this ruler (sha256 of the file bytes). A change to either is a change of the ruler: a barrier, not a fix.
REFEREE_SHA256 = {
    "j1_twin.py": "ce5cb7f10fe1a0278760c29de8c36010802982fc5e48221c70ea6b5117e184ff",
    "j1_bench.py": "f58657234f5ed6fcaf62170b2c5cd2cee6923f9b9fb2d404fef1fbbaf93b24c6",
}
RING_SPEEDS_DEG_S = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
PARK_ERROR_MAX_DEG = 0.30  # Zach 2026-12-08 (relayed): softer is fine "even if it's less accurate", park error inside ~0.3 deg
REAL_PARK_BAND_NM = 1.17  # the real arm's friction band at the hang (11-13 ladder, j1_gains.py WHY): park error = band / kp
DAMPING_BAND = (0.40, 0.75)  # J1's targets entry: damping_ratio 0.55 -> pidtuna's band 0.55 - 0.15 .. 0.55 + 0.20


def _referee():
    for name, digest in REFEREE_SHA256.items():
        found = hashlib.sha256((DOCS / name).read_bytes()).hexdigest()
        assert found == digest, f"the referee {name} changed since this ruler froze ({found} != {digest})"
    sys.path.insert(0, str(DOCS))
    import j1_bench  # noqa: PLC0415
    import j1_twin  # noqa: PLC0415

    return j1_bench, j1_twin


@pytest.fixture(scope="module")
def a17(tmp_path_factory):
    from robot_skills.skills import tune_gains  # noqa: PLC0415

    bench, twin = _referee()
    folder = tmp_path_factory.mktemp("tune_gains_a17_j1")
    targets = bench.write_targets(folder / "pid_targets.json")
    robot, backend = bench.make_robot(twin.j1_truth(**bench.TWIN_OF_RECORD))
    run = tune_gains.run_tune_gains(robot, targets_path=targets, stage="bench", ledger_path=folder / "ledger.jsonl", compare_feedforward=False)
    return {"run": run, "robot": robot, "backend": backend, "bench": bench, "twin": twin, "targets": targets}


def _written(a17):
    from pidtuna import Gains  # noqa: PLC0415

    entry = a17["run"].report["joints"][a17["bench"].JOINT]
    return Gains(float(entry["deployed"]["kp"]), float(entry["deployed"]["kd"])), entry


def test_a17_an_unsafe_as_found_is_replaced_not_kept(a17):
    """R5: the stock J1 board fails the dead band bound, so the bench writes; memory says why."""
    run, bench, twin = a17["run"], a17["bench"], a17["twin"]
    assert run.result == "SUCCESS", f"the bench ended {run.result}: {run.report.get('result')} / {run.state.blackboard.get('last_error')}"
    written, entry = _written(a17)
    assert not entry.get("kept_as_found"), f"kept the as-found board: {entry.get('as_found')}"
    stock = twin.gains_of(twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE)
    assert not (math.isclose(written.kp, stock.kp, rel_tol=1e-6) and math.isclose(written.kd, stock.kd, rel_tol=1e-6)), "wrote the as-found back"
    memory = dict(run.state.blackboard["pid_gains"][bench.JOINT])
    assert "dead band" in str(memory.get("as_found_unsafe", "")), f"memory does not say the as-found failed the dead band: {memory}"
    assert backend_wrote(a17), "the board's stored gains did not change"
    assert a17["backend"].writes >= 3000, f"{a17['backend'].writes} commands: the tune did not play through the robot"


def backend_wrote(a17) -> bool:
    from dataclass_values import plain  # noqa: PLC0415

    bench, twin = a17["bench"], a17["twin"]
    settings = {name: float(plain(value)) for name, value in a17["robot"].joints.settings().items()}
    written, _ = _written(a17)
    stored_kp, stored_kd = settings[bench.KP_KEY], settings[bench.KD_KEY]
    # R4: the board stores effective / scale (the targets entry's stock x14 / x16.8)
    return (math.isclose(stored_kp * twin.DEPLOYED_KP_SCALE, written.kp, rel_tol=1e-9)
            and math.isclose(stored_kd * twin.DEPLOYED_KD_SCALE, written.kd, rel_tol=1e-9)
            and not math.isclose(stored_kd, twin.BOARD_KD_NM_S_RAD, rel_tol=1e-9))


def test_a17_what_is_written_passes_the_bounds_and_parks_inside_the_limit(a17):
    from pidtuna.analytic import deadband_margin, gain_margin  # noqa: PLC0415
    from pidtuna.gains import bandwidth_of  # noqa: PLC0415

    bench = a17["bench"]
    written, _ = _written(a17)
    servo = bench.given_servo()
    model, loop = servo.priors, servo.loop
    _, damping = bandwidth_of(written, model)
    assert DAMPING_BAND[0] - 1e-6 <= damping <= DAMPING_BAND[1] + 1e-6, f"damping {damping:.3f} outside J1's band {DAMPING_BAND}"
    margin = gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, written, loop, model.stiffness_nm_rad)
    assert margin >= 2.0, f"gain margin {margin:.2f} < 2 on the stated loop"
    assert deadband_margin(written, loop) >= 1.0 - 1e-9, f"dead band margin {deadband_margin(written, loop):.3f} < 1"
    park = math.degrees(REAL_PARK_BAND_NM / written.kp)
    assert park <= PARK_ERROR_MAX_DEG, f"real park error estimate {park:.3f} deg > {PARK_ERROR_MAX_DEG} (kp {written.kp:.1f} N.m/rad)"


def test_a17_what_is_written_does_not_ring_on_the_twin(a17):
    bench, twin = a17["bench"], a17["twin"]
    written, _ = _written(a17)
    kp_scale, kd_scale = written.kp / twin.BOARD_KP_NM_RAD, written.kd / twin.BOARD_KD_NM_S_RAD
    truth = twin.j1_truth(**bench.TWIN_OF_RECORD)
    rings = [(speed, round(r.line_hz, 1)) for speed in RING_SPEEDS_DEG_S if (r := twin.ring_test(kp_scale, kd_scale, speed, truth)).ring]
    assert not rings, f"kp x{kp_scale:.2f} / kd x{kd_scale:.2f} rings on the twin of record at (deg/s, Hz) {rings}"
    # and the ruler's own sanity: the as-found rings on the same twin (else this gate could not fail)
    assert twin.ring_test(twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE, 20.0, truth).ring, "the referee's twin no longer rings as found"
