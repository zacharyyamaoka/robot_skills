#!/usr/bin/env python3
"""Build /home/bam/bam_ws/reports/tune-gains-w1-2026-12-08.html: W1's stick-then-jump, its friction identified from the real moves, and
the twin oracle (which FAILS: no friction or load-timing hypothesis reproduces the real lurches), with what is missing.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/build_w1_report.py

Reads OUT/legs.json (w1_legs.py) and OUT/identify.json (w1_identify.py); replays the example moves through w1_twin itself. numpy + stdlib
only (the J1 builder's inline-SVG plot), angles in degrees.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import w1_legs  # noqa: E402
import w1_twin as tw  # noqa: E402
from build_j1_report import esc, sha, svg_plot  # noqa: E402

OUT = Path("/home/bam/bam_ws/reports/tune-gains-w1-2026-12-08.html")
EXAMPLES = ("20261208T163016Z", "20261208T231635Z", "20261208T030530Z")
C = {"real": "#c0392b", "stick": "#2471a3", "load": "#1e8449", "ff": "#d68910", "tq": "#8e44ad", "tilt": "#7f8c8d"}


def example_figure(legs: list[dict], session: str, record: tw.LoadModel, friction: tw.Friction) -> str:
    leg = next(l for l in legs if l["session"] == session and l["trip"] == "lurch")
    m = tw.prepare(leg)
    t = (m.t - m.t[m.trip_row]) * 1000.0
    real = np.degrees(m.q - m.cmd)
    stick = tw.replay(m, ff=m.ff, load=tw.needed(m, tw.LoadModel()), friction=friction, stop_at_trip=False)
    worst = tw.replay(m, ff=m.ff, load=tw.needed(m, tw.LoadModel(1.0, 1.2)), friction=friction, stop_at_trip=False)
    n = len(stick.error_deg)
    err = svg_plot([("real board - command", C["real"], t, real, False), ("twin, stiction only (FF exact)", C["stick"], t[:n], stick.error_deg, False),
                    ("twin, real load 1 tick behind the FF, x1.2", C["load"], t[: len(worst.error_deg)], worst.error_deg, True)],
                   x_label="ms from the real trip tick", y_label="W1 error deg", hlines=((0.7, "#999", "0.7 deg step line"),), vlines=((0.0, "trip"),), height=260)
    tilt = np.degrees(np.asarray(leg["tilt"], float))
    l2 = tilt - np.degrees(m.q)
    l2 = l2 - l2[0]
    torque = svg_plot([("sent feed-forward N.m", C["ff"], t, m.ff, False), ("board torque N.m", C["tq"], t, m.torque, False),
                       ("static hold (interpolated) N.m", "#999", t, m.hold, True)], x_label="ms from the real trip tick", y_label="N.m",
                      vlines=((0.0, "trip"),), height=220)
    space = svg_plot([("W1 command (from rest) deg", "#555", t, np.degrees(m.cmd - m.cmd[0]), True), ("W1 board (from rest) deg", C["real"], t, np.degrees(m.q - m.q[0]), False),
                      ("claw tilt in space deg", C["tilt"], t, tilt, False), ("L2 measured (tilt - W1, from rest) x -1 deg", C["stick"], t, -l2, False)],
                     x_label="ms from the real trip tick", y_label="deg", vlines=((0.0, "trip"),), height=240)
    return (f"<h3>{esc(m.id)} ({m.amps:g} A, command peak {m.peak_cmd_deg_s:.0f} deg/s, real step {leg['trip_step_deg']:+.2f} deg)</h3>"
            f"{err}{torque}{space}")


def friction_figure(d: dict) -> str:
    f = d["friction_fit"]
    v = np.linspace(0.03, 1.4, 80)
    fit = f["coulomb_nm"] + f["stribeck_excess_nm"] * np.exp(-(v / f["stribeck_rad_s"]) ** 2) + f["viscous_nm_s_rad"] * v
    bf, bh = d["friction_bins_fit"], d["friction_bins_held"]
    return svg_plot([("fit (FIT half)", C["load"], np.degrees(v), fit, False),
                     ("FIT bins, median", C["stick"], [math.degrees(b["speed_rad_s"]) for b in bf], [b["median_nm"] for b in bf], True),
                     ("HELD_OUT bins, median", C["real"], [math.degrees(b["speed_rad_s"]) for b in bh], [b["median_nm"] for b in bh], True),
                     ("box FF Coulomb 0.086", "#999", [2, 80], [0.086, 0.086], True)],
                    x_label="W1 speed deg/s", y_label="friction N.m", y_range=(0.0, 0.16), height=260)


def steps_figure(d: dict) -> str:
    rows = [r for r in d["oracle"][tw.LoadModel().label()]["rows"] if r["trip_real"]]
    rows.sort(key=lambda r: r["real_step"])
    x = np.arange(len(rows))
    rec = {r["id"]: r for r in d["oracle"][d["record"]]["rows"]}
    return svg_plot([("real step (trip tick)", C["real"], x, [r["real_step"] for r in rows], False),
                     ("twin largest step, stiction only", C["stick"], x, [r["twin_max_step"] for r in rows], False),
                     ("twin largest step, model of record", C["load"], x, [rec[r["id"]]["twin_max_step"] for r in rows], True)],
                    x_label="HELD_OUT lurch trips (sorted by real step)", y_label="deg", hlines=((0.7, "#999", "0.7 line"),), height=240)


def rates(legs: list[dict]) -> str:
    rows = []
    load = [l for l in legs if l["trip"] in (None, "lurch") and l["ff_rise_nm"] >= 0.2]
    for amps in (2.0, 3.0, 4.0):
        for lo, hi in ((0, 40), (40, 50), (50, 60), (60, 200)):
            mine = [l for l in load if l["amps"] == amps and lo <= l["peak_cmd_deg_s"] < hi]
            if mine:
                trips = sum(l["trip"] == "lurch" for l in mine)
                rows.append(f"<tr><td>{amps:g} A</td><td>{lo}-{hi if hi < 200 else ''} deg/s</td><td>{len(mine)}</td><td>{trips}</td><td>{100 * trips / len(mine):.1f} %</td></tr>")
    return "<table><tr><th>current</th><th>W1 command peak</th><th>moves with the load term</th><th>lurch trips</th><th>rate</th></tr>" + "".join(rows) + "</table>"


def models_table(d: dict) -> str:
    ranked = sorted(d["fit_scores"].items(), key=lambda item: item[1]["rms_deg"])
    best_tp = max(d["fit_scores"].items(), key=lambda item: (item[1]["tp"], -item[1]["fp"]))
    rows = []
    for label, s in [*ranked[:6], best_tp, (tw.LoadModel().label() + " (stiction only)", d["fit_scores"][tw.LoadModel().label()])]:
        rows.append(f"<tr><td>{esc(label)}</td><td>{s['rms_deg']:.3f}</td><td>{s['tp']}</td><td>{s['fn']}</td><td>{s['fp']}</td><td>{s['tn']}</td></tr>")
    held = "".join(f"<tr><td>{esc(k)}</td><td>{v['rms_deg']:.3f}</td><td>{v['tp']}</td><td>{v['fn']}</td><td>{v['fp']}</td><td>{v['tn']}</td></tr>"
                   for k, v in d["oracle"].items())
    head = "<tr><th>load model</th><th>error RMS vs real, deg</th><th>TP</th><th>FN</th><th>FP</th><th>TN</th></tr>"
    return (f"<p>FIT ({d['fit_moves']} moves with the load term, {len(d['fit_scores'])} models; top 6 by RMS, the most-trips one, and stiction only):</p>"
            f"<table>{head}{''.join(rows)}</table><p>HELD_OUT ({d['held_moves']} moves), run once:</p><table>{head}{held}</table>")


def main() -> None:
    legs = w1_legs.load()
    d = json.loads((tw.OUT / "identify.json").read_text())
    record, friction = tw.LoadModel.of_record(), tw.Friction.of_record()
    f, b, bh = d["friction_fit"], d["breakaway_fit"], d["breakaway_held"]
    lurch = [l for l in legs if l["trip"] == "lurch"]
    stop_speeds = []
    for l in lurch:
        q, t = np.degrees(np.asarray(l["q"])), np.asarray(l["t"])
        k = l["trip_row"]
        stop_speeds.append(float(np.min(np.abs(np.diff(q[k - 4:k]) / np.diff(t[k - 4:k])))))
    held_rec = d["oracle"][d["record"]]
    verdict = (f"FAIL at the oracle (step 3): W1's twin does NOT reproduce the stick-then-jump. With the friction identified from "
               f"{d['friction_samples']['fit']} real FIT ticks (Coulomb {f['coulomb_nm']:.3f} N.m, no Stribeck, no viscous; breakaway median "
               f"{b['midpoint_p10_p50_p90_nm'][1]:.3f} N.m) the twin trips on {held_rec['tp']} of {held_rec['tp'] + held_rec['fn']} HELD_OUT lurches "
               f"(stiction only: {d['oracle'][tw.LoadModel().label()]['tp']}), and its steps on the real trips stay 0.2-0.9 deg against the real 0.75-1.14. "
               "Stiction is not the mechanism: W1 is still moving (>= 9 deg/s) before 30 of 31 jumps, and the box already feeds forward the Coulomb friction the data shows. "
               "So no fix (a), (b) or (c) was tuned or swept: per the brief, the work stops at the oracle.")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>W1 stick-then-jump</title><style>
:root{{--bg:#fff;--fg:#1b1b1b;--muted:#666;--line:#ddd;--ok:#e8f6ec;--bad:#fdecea}}
@media (prefers-color-scheme: dark){{:root{{--bg:#16181a;--fg:#e6e6e6;--muted:#9aa;--line:#333;--ok:#173322;--bad:#3a1d1a}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:16px}}
h1{{font-size:1.5em}} h2{{margin-top:1.8em;border-bottom:1px solid var(--line)}} .note{{color:var(--muted);font-size:.9em}}
table{{border-collapse:collapse;margin:.6em 0;max-width:100%;display:block;overflow-x:auto}} td,th{{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}}
.plot{{width:100%;height:auto}} .frame{{fill:none;stroke:var(--line)}}
.grid{{stroke:var(--line);stroke-width:.6}} .vmark{{stroke:#888;stroke-dasharray:2 3}} .tick{{font-size:11px;fill:var(--muted)}} .axis{{font-size:12px;fill:var(--fg)}}
.legend{{font-size:12px;margin:-4px 0 12px}} .key{{margin-right:14px;white-space:nowrap}} .key i{{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle}}
code{{font-size:.92em}} .verdict{{font-size:1.05em;padding:10px;border-left:4px solid #c0392b;background:var(--bad)}}
</style></head><body>
<h1>W1 stick-then-jump: friction identified, twin oracle FAILS</h1>
<p class="verdict">{esc(verdict)}</p>

<h2>What the real arm does</h2>
<ul>
<li>{len(lurch)} lurch trips in {len(legs)} W1 moves over {len({l['session'] for l in legs})} sessions of 2026-12-08 (+1 command jump). {sum(l['ff_rise_nm'] >= 0.2 for l in lurch)} of them sit on the last ticks of a move whose
feed-forward carries the box's load term (W1_FF_DYNAMIC, the descent to the grasp): the sent FF climbs 0.3 -> 0.75-0.8 N.m in two ticks while the command decelerates.</li>
<li><b>It does not stick.</b> W1's slowest tick in the 3 ticks before the jump is >= 9 deg/s in {sum(s >= 9 for s in stop_speeds)} of {len(stop_speeds)} (median {np.median(stop_speeds):.0f} deg/s; a stuck board reads 0). The one at 0 (033029Z@2106) is a 1.3 deg command step after a stop, a command jump under the 100 deg/s line. W1 lags 0.3-0.7 deg while moving, then runs 45-90 deg/s against a 10-20 deg/s command.</li>
<li>The claw's tilt in space moves only +0.1-0.9 deg on the jump tick while L2 (tilt - W1) keeps turning: the five-bar is still moving when the plan has nearly stopped.</li>
</ul>
<h3>Trip rate on the moves that carry the load term</h3>{rates(legs)}
<p class="note">Rates are per W1 move with the load term (|ff - rest| >= 0.2 N.m), not per cycle. 2 A sessions ran the unset 1.0 N.m software cap, 4 A ones kt x 4 A = 2.1 N.m.</p>

<h2>Three real trips, the twin beside them</h2>
{''.join(example_figure(legs, s, record, friction) for s in EXAMPLES)}

<h2>Friction, identified (FIT) and checked (HELD_OUT)</h2>
{friction_figure(d)}
<table><tr><th>quantity</th><th>FIT</th><th>HELD_OUT</th><th>how</th></tr>
<tr><td>Coulomb (kinetic)</td><td>{f['coulomb_nm']:.3f} N.m</td><td>RMS of the fit on HELD_OUT ticks {d['friction_held_rms_nm']:.3f} N.m</td><td>board torque - static hold on steady ticks, {d['friction_samples']['fit']} / {d['friction_samples']['held']} ticks</td></tr>
<tr><td>Stribeck excess</td><td>{f['stribeck_excess_nm']:+.3f} N.m (none)</td><td>bins flat 0.065-0.10 N.m from 4 to 60 deg/s</td><td>grid over the Stribeck speed 0.05-0.8 rad/s</td></tr>
<tr><td>viscous</td><td>{f['viscous_nm_s_rad']:+.3f} N.m.s/rad (none)</td><td></td><td></td></tr>
<tr><td>breakaway from rest, p10/p50/p90</td><td>{' / '.join(f'{x:.3f}' for x in b['midpoint_p10_p50_p90_nm'])} N.m ({b['stuck_starts']} of {b['starts']} starts stuck >= 1 tick)</td><td>{' / '.join(f'{x:.3f}' for x in bh['midpoint_p10_p50_p90_nm'])} N.m</td><td>midpoint of [largest |tau - hold| while still, |tau - hold| on the first moved tick]</td></tr>
</table>
<p>W1's measured friction is Coulomb only and is already in the box's feed-forward (gains file <code>coulomb.W1 = 0.086</code> vs {f['coulomb_nm']:.3f} identified). A
friction feed-forward through the existing switches has nothing left to add, so fix (b) as briefed is a no-op. Gearbox: GIM4305-10 is 10:1 (board
<code>rotor_to_output_ratio 0.1</code>, rotor encoder 16384 cpr); no backlash figure is on record.</p>

<h2>The oracle: load models against the real board</h2>
<p>The twin (rigid W1, 0.005 kg.m^2, the board's 200 Hz PLL and current loop, the identified friction) replays each real move's command and
sent feed-forward against a real load = static hold x (1 + gain x a / g), where a is the box's own load term {esc('delayed, scaled, or put through a 2nd-order five-bar response')}.
Delay 0 / gain 1 means the FF is exactly right (stiction only).</p>
{models_table(d)}
{steps_figure(d)}

<h2>What is missing (why the oracle fails)</h2>
<ul>
<li><b>The real load during the descent.</b> The archive records the five-bar's measured joints only on the plan's own moves (timeline.npz), not on first_grasp's
descents where every lurch happens. So the W1 pivot's real acceleration there is unknown, and every load model here is a guess shaped from the FF. The best ones
still leave the lag phase out: the real board falls 0.3-0.6 deg behind before the jump, the twin 0.1-0.2.</li>
<li><b>The board's torque at the jump reads low (0.0-0.35 N.m) while the claw accelerates forward.</b> For a rigid W1 that means the load nearly vanished (the pivot
dropping near 1 g), the opposite of the FF's +8-9 m/s^2. Either the pivot really does that (the five-bar's own stop), or W1 is not rigid at 50 Hz (claw / gear
compliance). Both need a measurement this data does not have.</li>
<li>To close it: log the five-bar's measured J2 / C1 on the descents (the same 50 Hz rows as wrist_timeline), then rerun <code>w1_identify.py</code> with the measured pivot
acceleration as the load.</li>
</ul>

<h2>Not done, on purpose</h2>
<ul><li>No TuneGains bench, no W1 targets file, no sweep of (a)/(b)/(c): the brief stops at a failed oracle, and a PD tuned on a twin that cannot make the failure
cannot be shown to remove it.</li>
<li>No real arm, no board touched.</li></ul>

<p class="note">Built from robot_skills {esc(sha('/home/bam/bam_ws/src/core/robot_skills'))}; pidtuna {esc(sha('/home/bam/pidtuna'))}. Scripts: docs/tune_gains/w1_legs.py,
w1_twin.py, w1_identify.py, build_w1_report.py. Data: /home/bam/bam_ws/reports/media/tune-gains-w1-2026-12-08/.</p>
</body></html>"""
    OUT.write_text(page)
    print("wrote", OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
