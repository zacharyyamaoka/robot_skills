"""follow_surface studies on the UR5e MuJoCo bench (robot_controllers bench/surface.py):

1. Does the re-check improve edge localization? Edge error vs the true edge with and without it, over scenes, speeds and
   seeds, and the time it adds.
2. The all-angles grid: every plane orientation of tests/test_follow_surface_acceptance.py, with and without an edge.

    PYTHONPATH=src:tests <robot_controllers venv> python docs/follow_surface_study.py
    -> <robot_controllers>/reports/media/force-surface-following-2026-12-01/{recheck_study,angles_study}.json
"""

from __future__ import annotations

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).absolute().parents[1]
sys.path[:0] = [str(HERE / "src"), str(HERE / "tests")]
OUT = HERE.parent / "robot_controllers" / "reports" / "media" / "force-surface-following-2026-12-01"
SCENES = ("table_edge", "column_edge", "vertical_wall")
SPEEDS = (0.025, 0.05, 0.10)
SEEDS = (0, 1, 2, 3, 4)
FRACTION = 0.25


def _recheck_run(job):
    from follow_surface_bench import driver
    from robot_controllers.bench import surface as S

    scene_name, speed, seed, recheck = job
    scene = dataclasses.replace(S.SCENES[scene_name], speed_m_s=speed)
    log = S.run_surface(scene, driver_factory=driver(recheck=recheck, recheck_speed_fraction=FRACTION), seed=seed)
    m = S.surface_metrics(log)
    done = log.t[log.rows["running"] < 0.5]
    return {"scene": scene_name, "speed_m_s": speed, "seed": seed, "recheck": recheck,
            "edge_error_mm": m.get("edge_error_mm"), "first_edge_error_mm": m.get("first_edge_error_mm", m.get("edge_error_mm")),
            "steps_named": m["steps_named"], "time_to_answer_s": float(done[0]) if len(done) else None,
            "drop_below_surface_mm": m.get("drop_below_surface_mm"), "force_peak_n": m["force_peak_n"]}


def _angle_run(job):
    from follow_surface_bench import driver
    from robot_controllers.bench import surface as S

    name, about_x, about_y, edge = job
    scene = S.plane_scene(name, about_x, about_y, edge=edge)
    feasible, why = S.ik_feasible(S.scene_model(scene), scene)
    row = {"name": name, "about_x_deg": about_x, "about_y_deg": about_y, "edge": edge, "normal": list(scene.n),
           "feasible": feasible, "why": why}
    if feasible:
        m = S.surface_metrics(S.run_surface(scene, driver_factory=driver()))
        row.update({k: m.get(k) for k in ("steps_named", "edge_error_mm", "drop_below_surface_mm", "contact_fraction_pct",
                                          "force_rms_error_n", "force_peak_n")})
    return row


def main():
    from test_follow_surface_acceptance import ANGLES, INFEASIBLE

    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, v, seed, r) for s in SCENES for v in SPEEDS for seed in SEEDS for r in (False, True)]
    angle_jobs = [(n, a, b, e) for n, a, b in ANGLES + tuple((k, *v[:2]) for k, v in INFEASIBLE.items()) for e in (True, False)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_recheck_run, jobs))
        angles = list(pool.map(_angle_run, angle_jobs))
    (OUT / "recheck_study.json").write_text(json.dumps({"fraction": FRACTION, "rows": rows}, indent=1) + "\n")
    (OUT / "angles_study.json").write_text(json.dumps({"rows": angles}, indent=1) + "\n")
    import numpy as np

    for s in SCENES:
        for v in SPEEDS:
            off = [r for r in rows if r["scene"] == s and r["speed_m_s"] == v and not r["recheck"]]
            on = [r for r in rows if r["scene"] == s and r["speed_m_s"] == v and r["recheck"]]
            f = lambda rs, k: np.array([r[k] for r in rs if r[k] is not None], float)  # noqa: E731
            print(f"{s:12s} {v * 1e3:4.0f} mm/s  off {f(off, 'edge_error_mm').mean():5.2f}±{f(off, 'edge_error_mm').std():4.2f} mm"
                  f"  on {f(on, 'edge_error_mm').mean():5.2f}±{f(on, 'edge_error_mm').std():4.2f} mm"
                  f"  time +{f(on, 'time_to_answer_s').mean() - f(off, 'time_to_answer_s').mean():4.2f} s")


if __name__ == "__main__":
    main()
