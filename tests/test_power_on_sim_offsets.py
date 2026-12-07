"""power_on_sim's hidden five-bar offsets switch (default off): with none given, sim2real's plant keeps its fixed offsets; with
some, the plant resets with them and the module constant is restored afterwards (setup-routines-sim, 2026-12-06)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("sim2real.sim.homing.fullarm_plant", reason="sim2real's full-arm homing plant")
pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import power_on_sim as P  # noqa: E402
from sim2real.sim.homing import fullarm_plant as plant  # noqa: E402


def test_default_off_keeps_the_plants_offsets():
    before = dict(plant.FIVEBAR_HIDDEN_RAD)
    with P.hidden_fivebar_offsets(None) as used:
        assert plant.FIVEBAR_HIDDEN_RAD == before
    assert used == {"J1": pytest.approx(math.degrees(before["revolute_3"])), "J2": pytest.approx(math.degrees(before["revolute_6"])),
                    "C1": pytest.approx(math.degrees(before["revolute_7"]))}
    assert P.draw_cell.__defaults__ == (None,)


def test_given_offsets_are_hidden_then_restored():
    before = dict(plant.FIVEBAR_HIDDEN_RAD)
    with P.hidden_fivebar_offsets({"J1": 10.0, "J2": -120.0, "C1": 45.0}) as used:
        assert plant.FIVEBAR_HIDDEN_RAD["revolute_6"] == pytest.approx(math.radians(-120.0))
        assert used == pytest.approx({"J1": 10.0, "J2": -120.0, "C1": 45.0})
    assert plant.FIVEBAR_HIDDEN_RAD == before
