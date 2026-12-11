"""BringUp.home_recentre_edge_deg: when the homing sweep's own sine estimate sits near the covered edge (or the sweep refused with
it still inside), the bring-up moves there and sweeps once more (commission.sweep_off_centre; BringUp's WHY)."""

from __future__ import annotations

import math
from types import SimpleNamespace

from robot_skills.tasks.commission import REAL_CAN11, TWIN, sweep_off_centre


def report(sine_deg, covered=(124.86, 133.25), refused=""):
    return SimpleNamespace(sweep={"sine_bottom_rad": math.radians(sine_deg), "covered_deg": covered}, refused=refused)


def test_a_centred_sweep_is_not_rerun():
    assert sweep_off_centre(report(129.0), 3.0) is None


def test_a_bottom_near_the_covered_edge_is_rerun_about_the_sine_estimate():
    assert abs(math.degrees(sweep_off_centre(report(127.04), 3.0)) - 127.04) < 1e-9


def test_a_refused_sweep_with_its_estimate_inside_is_rerun_and_one_outside_is_not():
    assert sweep_off_centre(report(129.0, refused="the refined zero (153.14 deg) left the swept angles"), 3.0) is not None
    assert sweep_off_centre(report(140.0, refused="outside"), 3.0) is None


def test_only_the_real_profile_recentres():
    assert REAL_CAN11.home_recentre_edge_deg == 3.0 and TWIN.home_recentre_edge_deg is None
    assert sweep_off_centre(report(127.04), None) is None and sweep_off_centre(None, 3.0) is None
