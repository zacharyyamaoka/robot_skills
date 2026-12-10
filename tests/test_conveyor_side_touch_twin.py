"""A side touch on a rail's inner face reads its contact on the bam_fb_v2 contact twin (examples/conveyor_cell_sim.py's touch).

setup-routines-fixes, 2026-12-06: the power-on sim's seed 23 (cold plug-in, its second flight of conveyor touches) pressed the right
rail's face at rs0 for the whole press timeout without a contact: the claw met the face and the soft wrist yielded, so the commanded
lead went into W1 (0.2 -> 1.0 deg) while J2 / C1's lead and torque did not grow, and the touch watched J2 / C1 only. The rig reads its
belt touches on W1's onset (bam_ws memory belt-touch-window); the sim's touch watches W1 at the rig's levels too.

Slow (~1-2 min, one MuJoCo touch): skipped without the twin's stack (tests/twins.py's recipe).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco", reason="the full-arm contact twin (tests/twins.py's stack)")
pytest.importorskip("sim2real.hardware", reason="the full-arm contact twin")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import conveyor_cell_sim as S  # noqa: E402

SEED = 23
# rs0 as the power-on sim planned it for seed 23 (touch_set_2026-12-02T122400Z.json): its start, approach and surface
RS0 = {"name": "rs0", "start_xyz_m": [0.543545, -0.08, 0.096], "approach_dir": [1.0, 0.0, 0.0], "surface": "rail_right_side"}
SECOND_FLIGHT_SEED = SEED * 1000 + 26 + 24     # the cell's per-touch seed on its second flight (26 touches flown, rs0 is the 25th)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "homing lane (2026-12-10): green at setup-routines-fixes cb0eca2 and at 7219320, red from af0a604 on - the run needs the command "
    "to lead past main's force ceiling (lead <= max_force_n / k; before breakaway <= breakaway_force_n / k), which this branch "
    "restored. At 6 N friction holds rs0 5.2-6.8 N behind its start on every seed / point / claw turn tried (truth: the claw never "
    "meets the face); raising max / breakaway_force_n for side touches is Zach's call"))
def test_a_side_touch_on_a_yielding_wrist_reads_the_rail_face():
    truth = S.draw_world(SEED).model()
    settings = {k: v for k, v in S.touch_settings().items() if k != "safety"}
    job = {"touch": dict(RS0), "vertex": {"yaw_deg": 0.0}, "geom": S.contact_geom(truth, RS0), "seed": SECOND_FLIGHT_SEED,
           "settings": settings, "travel_m": 0.028}
    result = S._touch_job(job)
    stops = [e["stopped_by"] for e in result["events"] if e["kind"] == "sample_done"]
    assert result["first_contact_t_s"] is not None, "the twin's claw must meet the face"
    assert stops == ["force"], stops
    assert result["call"]["contact_s_m"] is not None
