"""FeelConveyor retries a touch that pressed without reading, from a nearby point on the same surface, within the same force
bounds (homing-fixes round 2, 2026-12-10: with touch_off's ceiling restored, seed 23's far conveyor touches stopped on press_timeout;
max_force_n is Zach's to raise, a re-plan is not). A run that aborted on the press timeout ([ba1256]) is never retried."""

from __future__ import annotations

from types import SimpleNamespace

from robot_skills.skills.calibrate.conveyor_touch_plan import TouchLayout, retry_touches
from robot_skills.skills.leaves import feel_conveyor

DRAWING = SimpleNamespace(ref_xyz_m=(0.35, 0.04, 0.0), travel_yaw_rad=0.0, rail_inner_m=0.2, rail_top_above_belt_m=0.03,
                          rail_top_width_m=0.02, belt_length_m=0.5)
LAYOUT = TouchLayout(belt_grid=(2, 2), rail_stations=1, replan_unread=True)   # the sim cells opt in (round 3)


class Cell:
    """Flies each touch as its own run; touches named in `stuck` press without reading."""

    joint_names = ("a", "b")

    def __init__(self, stuck=(), one_run=False):
        self.stuck, self.one_run, self.flights, self.kept = set(stuck), one_run, [], None

    def calibration_context(self):
        return {"now_utc": "2026-12-10T00:00:00Z", "homed": True}

    def conveyor_nominal(self):
        return DRAWING

    def touch_reach(self, touch, travel_m):
        return touch

    def touch_layout(self):
        return LAYOUT

    def touch_settings(self):
        from robot_skills.skills.calibrate.touch_off import SafetyTrip

        return {"stop_residual_nm": {"a": 0.35}, "safety": SafetyTrip(load_nm={"a": 6.0}, short_nm={"a": 15.0})}

    def run_touch_off(self, spec):
        self.flights.append([t.name for t in spec.touches])
        calls, aborted = [], False
        for t in spec.touches:
            if aborted:
                calls.append(None)
                continue
            stuck = t.name in self.stuck
            trace = {"t_s": [0.0, 1.0], "s_m": [0.0, 0.03], "s_cmd_m": [0.0, 0.03], "q_rad": [[0.1, 0.2], [0.1, 0.2]],
                     "xyz_m": [list(t.start_xyz_m), list(t.start_xyz_m)], "contact_s_m": None if stuck else 0.02}
            calls.append({"name": t.name, "contact_s_m": None if stuck else 0.02, "contact_q_rad": None if stuck else {"a": 0.1, "b": 0.2},
                          "samples": 0 if stuck else 2, "spread_m": None,
                          "out": {"stopped_by": "press_timeout" if stuck else "force", "traces": [trace]}})
            aborted = stuck and self.one_run
        return calls, [f"run_{t.name}" for t in spec.touches]

    def keep_touch_set(self, doc):
        self.kept = doc
        return "/dev/null"


def test_a_touch_that_pressed_unread_is_retried_nearer_the_reference_and_its_contact_kept():
    cell = Cell(stuck={"b03"})
    status, out = feel_conveyor.tick({}, {"robot": cell})
    assert status == "SUCCESS"
    assert len(cell.flights) == 2 and cell.flights[1] == ["b03r0"], cell.flights
    rows = {r["name"]: r for r in cell.kept["touches"]}
    assert rows["b03r0"]["surface"] == "belt" and rows["b03r0"]["q_contact_rad"]
    b03, retry = rows["b03"]["start_xyz_m"], rows["b03r0"]["start_xyz_m"]
    assert abs(abs(retry[0] - 0.35) - (abs(b03[0] - 0.35) - LAYOUT.retry_step_m)) < 1e-6, (b03, retry)   # 30 mm nearer, along travel
    assert retry[1:] == b03[1:]


def test_a_run_aborted_on_the_press_timeout_is_not_retried():
    cell = Cell(stuck={"b01"}, one_run=True)
    feel_conveyor.tick({}, {"robot": cell})
    assert len(cell.flights) == 1, cell.flights


def test_no_retry_when_every_touch_read_or_retries_are_off():
    cell = Cell()
    feel_conveyor.tick({}, {"robot": cell})
    assert len(cell.flights) == 1
    admitted, refused = retry_touches(DRAWING, [], None, 0.03, TouchLayout(retry_step_m=0.0))
    assert admitted == [] and refused == []


def test_a_side_touch_is_retried_from_the_layouts_own_start_not_the_reach_moved_one():
    from dataclasses import replace

    from robot_skills.skills.calibrate.conveyor_touch_plan import candidate_touches

    planned = {t.name: t for t, _ in candidate_touches(DRAWING, LAYOUT)}
    moved = replace(planned["rs0"], start_xyz_m=(9.0, 9.0, 9.0))      # what a reach that pulled the start back would fly
    admitted, _ = retry_touches(DRAWING, [moved], None, 0.03, LAYOUT)
    assert admitted[0].start_xyz_m[1:] == planned["rs0"].start_xyz_m[1:]


def test_a_retry_that_also_presses_unread_is_followed_by_the_next_candidate():
    cell = Cell(stuck={"rs0", "rs0r0"})
    feel_conveyor.tick({}, {"robot": cell})
    assert cell.flights[1:] == [["rs0r0"], ["rs0r1"]], cell.flights
    rows = {r["name"]: r for r in cell.kept["touches"]}
    assert rows["rs0r1"]["q_contact_rad"] and rows["rs0r1"]["surface"] == "rail_right_side"


def test_a_touch_no_retry_reads_is_named_in_refused_after_the_rounds():
    cell = Cell(stuck={"b00"} | {f"b00r{k}" for k in range(9)})
    feel_conveyor.tick({}, {"robot": cell})
    assert len(cell.flights) == 1 + LAYOUT.retry_rounds, cell.flights
    assert any(r["name"] == "b00" for r in cell.kept["refused"]), cell.kept["refused"]


class EarlyCell(Cell):
    """`early` touches trip far before their surface (a stall-gated trip in free air: seed 23's lt2 read 5.9 mm into a 20 mm
    standoff, nothing touched in the twin); the rest read at the drawn standoff."""

    def __init__(self, early=(), **kwargs):
        super().__init__(**kwargs)
        self.early = set(early)

    def run_touch_off(self, spec):
        calls, runs = super().run_touch_off(spec)
        for t, c in zip(spec.touches, calls):
            if c is not None and t.name in self.early:
                c["contact_s_m"] = 0.0059
                c["out"]["traces"][0]["contact_s_m"] = 0.0059
        return calls, runs


def test_a_contact_read_far_before_its_drawn_surface_is_screened_and_retried():
    """homing-fixes round 2 (2026-12-10): with the force ceiling restored, seed 23's lt2 stalled in free air and its stall-gated
    line tripped 5.9 mm into a 20 mm standoff; the fit took it as the left rail's top (1.43 mm off). A read in less than half the
    planned standoff is not the surface: it is kept as screened (no contact) and the touch is retried nearby."""
    cell = EarlyCell(early={"lt0"})
    feel_conveyor.tick({}, {"robot": cell})
    assert cell.flights[1] == ["lt0r0"], cell.flights
    rows = {r["name"]: r for r in cell.kept["touches"]}
    assert rows["lt0"]["q_contact_rad"] is None and rows["lt0"]["stopped_by"] == "screened_early", rows["lt0"]
    assert rows["lt0r0"]["q_contact_rad"] and cell.kept["by_surface"]["rail_left_top"] == 1


# ---- round 3 (2026-12-10, re-review): retries and the early-read screen fail closed - off unless a cell opts in ----

def test_retries_and_the_early_read_screen_are_off_by_default():
    assert TouchLayout().replan_unread is False


def test_a_cell_that_does_not_opt_in_gets_mains_single_flight_and_its_early_read_kept():
    default = TouchLayout(belt_grid=(2, 2), rail_stations=1)
    cell = EarlyCell(early={"lt0"}, stuck={"b03"})
    cell.touch_layout = lambda: default
    feel_conveyor.tick({}, {"robot": cell})
    assert len(cell.flights) == 1, cell.flights
    rows = {r["name"]: r for r in cell.kept["touches"]}
    assert rows["lt0"]["q_contact_rad"] and rows["lt0"]["stopped_by"] == "force", rows["lt0"]
    assert rows["b03"]["stopped_by"] == "press_timeout"
