"""The slow calibration's gravity on a joint with a rotor-locked torque ripple: the real CAN 11 joint (sim2real PEP 0004).

Run (device-free):

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/sim2real/src:/home/bam/dataclass_values/src \
        /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_calibrate_pendulum_ripple.py

WHY (2026-12-11, hardware off, sim first): six real slow calibrations gave gravity 4.06 to 4.58 N.m, 7.1 % run to run, against a 2 %
gate. sim2real PEP 0004 traced it to a ripple at 5 cycles per rotor turn (7.2 deg of output on the 10:1 joint, 0.05-0.21 N.m) whose
phase moves from run to run; the landed fit's [sin q, cos q] over +-6 deg reads part of it as gravity. sim2real's `ripple_noise`
twin (each copy carrying one real run's measured ripple and the measured reading noise) reproduces the real spread (6.2 % vs 7.1 %).

The gates, stated before the code (frozen; this file is the ruler):
- on that realistic twin, six copies with hidden gravity 8 % apart, the REAL_CAN11 bring-up's fit finds gravity within GATE (2 %)
  of the hidden value on EVERY copy; and the landed fit, on the same replays, misses 2 % on at least one (the gate can fail);
- on made-up legs with a k = 5 ripple at any phase, the ripple-aware fit is within 2 % and the landed one is not on every phase;
  with no ripple in the data, the ripple-aware fit scatters no more than the landed one (see that test's ruler correction);
- the twin bring-up (`TWIN`) is unchanged: its fit has no ripple columns.
"""

from __future__ import annotations

import dataclasses
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import pytest

DEG = math.pi / 180.0
GATE = 0.02
# one rotor turn is 36 deg of output on the 10:1 joint; 5 cycles per rotor turn is 50 cycles per output radian x 2 pi
K5_PER_RAD = 50.0
GRAVITY_SCALES = (0.92, 1.06, 0.97, 1.03, 0.95, 1.08)


def made_up_legs(gravity: float, ripple_nm: float, phase: float, seed: int = 7):
    import numpy as np

    from robot_skills.skills.calibrate.pendulum import SweepLeg

    rng = np.random.default_rng(seed)
    legs = []
    for index, speed in enumerate((3 * DEG, 5 * DEG, 8 * DEG)):
        for leg, sign in (("out", 1.0), ("back", -1.0)):
            angle = np.linspace(-6 * DEG, 6 * DEG, 300)[:: int(sign)]
            torque = (gravity * np.sin(angle) + sign * (0.78 - 0.4 * speed) + ripple_nm * np.sin(K5_PER_RAD * angle + phase)
                      + rng.normal(0.0, 0.05, len(angle)))
            legs.append(SweepLeg(index, leg, sign * speed, sign * speed, tuple(np.arange(len(angle)) * 0.01 + 20.0 * (2 * index + (sign < 0))),
                                 tuple(angle), tuple(torque)))
    return tuple(legs)


def test_the_real_profile_fits_the_k5_rotor_ripple_and_the_twin_profile_does_not():
    from robot_skills.tasks.commission import REAL_CAN11, TWIN

    assert REAL_CAN11.slow_fit_ripple_per_rad == (K5_PER_RAD,)
    assert TWIN.slow_fit_ripple_per_rad == ()


def test_on_made_up_legs_the_ripple_aware_fit_holds_2_percent_at_every_phase_and_the_landed_one_does_not():
    from robot_skills.tasks.pendulum_slow_fit import fit_slow_sweep

    gravity, landed_misses = 4.4, 0
    for k in range(8):
        legs = made_up_legs(gravity, 0.15, k * math.pi / 4)
        aware = fit_slow_sweep(legs, ripple_per_rad=(K5_PER_RAD,))
        assert aware.gravity_nm == pytest.approx(gravity, rel=GATE), k
        landed_misses += abs(fit_slow_sweep(legs).gravity_nm / gravity - 1.0) > GATE
    assert landed_misses >= 4


def test_with_no_ripple_in_the_data_the_ripple_aware_fit_costs_nothing():
    """RULER CORRECTION (2026-12-11, after the first run, named in the hand-off): this test first asked for 0.5 % on ONE noise
    draw. The made-up legs' own noise puts the LANDED fit 0.85 % off on that draw (4.437 against 4.4; the ripple-aware one 4.430),
    so 0.5 % measured the draw, not the cost of the extra columns. The cost is now measured as it was meant: over 20 draws the
    ripple-aware fit's scatter is no more than 10 % above the landed fit's, and every draw is inside the 2 % gate."""
    import numpy as np

    from robot_skills.tasks.pendulum_slow_fit import fit_slow_sweep

    aware, landed = [], []
    for seed in range(20):
        legs = made_up_legs(4.4, 0.0, 0.0, seed=seed)
        aware.append(fit_slow_sweep(legs, ripple_per_rad=(K5_PER_RAD,)).gravity_nm / 4.4 - 1.0)
        landed.append(fit_slow_sweep(legs).gravity_nm / 4.4 - 1.0)
    assert np.std(aware) <= 1.1 * np.std(landed), (np.std(aware), np.std(landed))
    assert max(abs(e) for e in aware) <= GATE


# ------------------------------------------------------------------------------------------------ the realistic twin


def copy_on_realistic_twin(copy: int) -> dict:
    """sim2real's `ripple_noise` copy `copy` with its hidden gravity scaled, replaying the real commands; both fits on one replay."""
    from functools import partial

    from sim2real.hardware import pendulum_gravity_spread as spread

    from robot_skills.tasks.commission import REAL_CAN11
    from robot_skills.tasks.pendulum_slow_fit import fit_slow_sweep

    cand = spread.candidate(spread.REALISTIC, copy)
    cand = dataclasses.replace(cand, twin=dataclasses.replace(cand.twin, gravity_nm=cand.twin.gravity_nm * GRAVITY_SCALES[copy]))
    replayed = spread.replay(cand)
    aware = spread.fit(replayed, fitter=partial(fit_slow_sweep, ripple_per_rad=REAL_CAN11.slow_fit_ripple_per_rad))
    landed = spread.fit(replayed)
    return {"copy": copy, "stop": replayed["stop"], "hidden_nm": float(cand.twin.gravity_nm), "aware_nm": float(aware.gravity_nm),
            "landed_nm": float(landed.gravity_nm), "aware_coulomb_nm": float(aware.coulomb_nm), "landed_coulomb_nm": float(landed.coulomb_nm)}


@pytest.fixture(scope="module")
def realistic():
    pytest.importorskip("bam_rack_twin")
    spread = pytest.importorskip("sim2real.hardware.pendulum_gravity_spread")
    assert spread.REALISTIC == "ripple_noise"
    with ProcessPoolExecutor(max_workers=len(GRAVITY_SCALES), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(copy_on_realistic_twin, range(len(GRAVITY_SCALES))))


def test_on_the_realistic_twin_the_real_profiles_fit_finds_gravity_within_2_percent_on_every_copy(realistic):
    for copy in realistic:
        assert copy["stop"] is None, copy
        assert abs(copy["aware_nm"] / copy["hidden_nm"] - 1.0) <= GATE, copy


def test_on_the_same_replays_the_landed_fit_misses_2_percent(realistic):
    misses = [c for c in realistic if abs(c["landed_nm"] / c["hidden_nm"] - 1.0) > GATE]
    assert len(misses) >= 1, realistic
