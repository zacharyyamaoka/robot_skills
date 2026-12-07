"""One Rerun recording per power-on scenario, from the run's own files (examples/power_on_sim.py + power_on_media.py).

    /home/bam/robot_dashboards/.venv/bin/python -I /home/bam/robot_skills/examples/power_on_rrd.py <run folder>

Writes <run>/<scenario>.rrd. Timeline `sim_s`: seconds since that plug-in, on the cell's one clock. What it holds:
  tree/log            every leaf of PowerOn.xml as it ran (SUCCESS / FAILURE / RUNNING), the condition's answer included
  twin/arm            the bam_fb_v2 twin (link origins as a line): the homing episode's traced poses (sim2real's MuJoCo plant),
                      then each conveyor touch at its measured contact joints
  twin/contacts       the conveyor contacts as they come in (belt, rail tops, rail faces)
  twin/depth_points   the background's belt as the depth camera saw it (the record's points, base frame)
  twin/truth_belt     the hidden true belt (sim only) the fit is graded on
  homing/<joint>      each joint's angle through the homing, deg
  hand_eye/arm        the arm at each hand-eye stop (the hand-eye box's model and frame: a separate world), green where the
                      camera saw marker #20
  hand_eye/camera_*   the true camera and the installed fit
  background/depth    the background map as an image (the record's depth_mm.png)
  results             the scenario's verdict per routine against the hidden truth
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

STICK = ("shoulder", "l1", "l2", "hard_stop", "hard_stop_2", "hard_stop_3", "moving_finger")
COLOURS = {"belt": (90, 160, 240), "rail_left_top": (240, 170, 60), "rail_right_top": (240, 170, 60),
           "rail_left_side": (220, 90, 90), "rail_right_side": (220, 90, 90)}


def local(run: Path, path: str) -> Path:
    """A path the run recorded, re-rooted on this run folder (the folder may have been moved since)."""
    p = Path(path)
    if p.exists() or "/deployment/" not in path:
        return p
    return run / "deployment" / path.split("/deployment/", 1)[1]


def results_text(row: dict) -> str:
    lines = [f"# {row['title']}", "", f"tree: **{row['result']}**; ran {', '.join(row['ran']) or 'nothing'}; "
             f"expected {', '.join(row['expected'])}; the plan agrees: {row['agrees']}", ""]
    for routine, proof in row.get("proof", {}).items():
        lines.append(f"- **{routine}**: {'PASS' if proof.get('passed') else 'FAIL'}")
        if routine == "homing":
            lines.append(f"  - worst zero error {proof['worst_deg']:.4f} deg (gate {proof['gate_deg']} deg); "
                         f"repeat {proof['repeat']['verdict']} ({(proof['repeat']['value_deg'] or 0):.3f} deg)")
        if routine == "hand_eye":
            lines.append(f"  - pick error at the belt worst {proof['pick_error_at_belt_mm']['worst']:.3f} mm "
                         f"(gate {proof['gate_mm']} mm); camera {proof['camera_position_error_mm']:.2f} mm, "
                         f"{proof['camera_rotation_error_deg']:.3f} deg")
        if routine == "background":
            lines.append(f"  - coverage {proof['coverage']:.3f}; |map - truth| p95 {proof['p95_abs_error_mm']:.2f} mm")
        if routine == "conveyor":
            for r in proof["table"]:
                lines.append(f"  - {r['quantity']}: error {r['error']:+.3f} {r['unit']}")
            lines.append(f"  - hover miss p95 {proof['hover']['p95_mm']:.3f} mm")
    return "\n".join(lines)


def write(run: Path, name: str, row: dict, figures: dict) -> Path:
    doc = json.loads((run / "scenarios" / name / "events.json").read_text())
    t0 = doc["t0"]
    path = run / f"{name}.rrd"
    rec = rr.RecordingStream("power_on_sim", recording_id=f"power-on-{name}")
    rec.save(path, default_blueprint=rrb.Blueprint(rrb.Horizontal(
        rrb.Vertical(rrb.Spatial3DView(origin="twin", name="bam_fb_v2 twin: homing, conveyor"),
                     rrb.Spatial3DView(origin="hand_eye", name="hand-eye world (the box's frame)")),
        rrb.Vertical(rrb.TextLogView(origin="tree", name="PowerOn: leaves as they ran"),
                     rrb.TimeSeriesView(origin="homing", name="homing: joints, deg"),
                     rrb.Spatial2DView(origin="background", name="background map"),
                     rrb.TextDocumentView(origin="results", name="results vs the hidden truth")),
        column_shares=[3, 2]), collapse_panels=True))

    def at(t_s):
        rec.set_time("sim_s", duration=max(0.0, float(t_s)))

    at(0.0)
    rec.log("results", rr.TextDocument(results_text(row), media_type=rr.MediaType.MARKDOWN), static=True)
    for r in doc["tree_rows"]:
        if r["status"] not in ("SUCCESS", "FAILURE", "RUNNING"):
            continue
        at(r["t_s"])
        level = rr.TextLogLevel.WARN if (r["kind"] == "action" and r["status"] == "FAILURE") else rr.TextLogLevel.INFO
        verb = {"condition": {"SUCCESS": "holds -> skip", "FAILURE": "does not hold -> do"},
                "action": {"RUNNING": "started", "SUCCESS": "done", "FAILURE": "FAILED"}}[r["kind"]].get(r["status"], r["status"])
        rec.log("tree/log", rr.TextLog(f"{r['node']}: {verb}   ({r['path'].split('/', 2)[-1]})", level=level))
    contacts, colours = [], []
    for e in doc["events"]:
        t = e["t"] - t0
        if e["kind"] == "homing":
            tr = e["trace"]
            for k in range(0, len(tr["t"]), 2):
                at(e["t0"] - t0 + tr["t"][k])
                if tr.get("sticks"):
                    rec.log("twin/arm", rr.LineStrips3D([tr["sticks"][k]], colors=[(200, 200, 210)], radii=0.006))
                for j, name_ in enumerate(("J1", "J2", "C1", "W1", "W2", "W3", "CLAW")):
                    value = (tr["link_deg"][k] or {}).get(name_) if isinstance(tr["link_deg"][k], dict) else tr["link_deg"][k][j]
                    if value is not None:
                        rec.log(f"homing/{name_}", rr.Scalars(float(value)))
        elif e["kind"] == "conveyor_touch":
            at(t)
            if e.get("links"):
                pts = [link[:3] for link in e["links"]]
                rec.log("twin/arm", rr.LineStrips3D([pts], colors=[(200, 200, 210)], radii=0.006))
            if e.get("contact_m"):
                contacts.append(e["contact_m"])
                colours.append(COLOURS.get(e.get("surface"), (255, 255, 255)))
                rec.log("twin/contacts", rr.Points3D(contacts, colors=colours, radii=0.004))
        elif e["kind"] == "conveyor_fit":
            at(t)
            evidence_path = local(run, e["record"])
            record = evidence_path.parent
            points = record / "depth_points_base.npy"
            if points.exists():
                P = np.load(points)
                rec.log("twin/depth_points", rr.Points3D(P[:: max(1, len(P) // 20000)], colors=[(120, 200, 140)], radii=0.0015))
            evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else {}
            truth = ((evidence.get("extra") or {}).get("truth") or evidence.get("truth") or {}).get("surface")
            if truth:
                grid = np.asarray(truth["xyz_m"], float).reshape(-1, 3)
                rec.log("twin/truth_belt", rr.Points3D(grid, colors=[(250, 120, 200)], radii=0.003))
            png = record / "depth_mm.png"
            if png.exists():
                rec.log("background/depth", rr.EncodedImage(path=png))
        elif e["kind"] == "hand_eye_belt_touches":
            at(t)
            felt = [p["xyz_base_m"] for p in e.get("felt") or []]
            if felt:
                rec.log("hand_eye/belt_touches", rr.Points3D(felt, colors=[(240, 170, 60)], radii=0.006))
    for stop in (figures.get(name) or {}).get("hand_eye_stops", []):
        at(stop["t"])
        rec.log("hand_eye/arm", rr.LineStrips3D([stop["points"]], colors=[(110, 220, 130) if stop["seen"] else (220, 110, 110)],
                                                radii=0.006))
    proof = (row.get("proof") or {}).get("hand_eye")
    if proof:
        at(row["sim_s"])
        for key, colour in (("camera_true", (250, 120, 200)), ("camera_fit", (110, 220, 130))):
            T = np.asarray(proof[key], float)
            rec.log(f"hand_eye/{key}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]), rr.TransformAxes3D(0.08))
    return path


def main(argv=None) -> int:
    run = Path((argv or sys.argv[1:])[0]).resolve()
    summary = json.loads((run / "summary.json").read_text())
    figures_path = run / "figures.json"
    figures = json.loads(figures_path.read_text()) if figures_path.exists() else {}
    for row in summary["scenarios"]:
        print(write(run, row["scenario"], row, figures))
    return 0


if __name__ == "__main__":
    sys.exit(main())
