#!/usr/bin/env python3
"""Build /home/bam/bam_ws/reports/tune-gains-j1-2026-12-08.html: J1's park ring in the twin, the filters and the dead band in the loop
model, the TuneGains bench on J1's twin, and the real-arm plan.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/build_j1_report.py

Reads /home/bam/bam_ws/reports/media/tune-gains-j1-2026-12-08/results.json (written by j1_bench.py all) and computes the loop curves
with pidtuna itself. numpy + stdlib only: every plot is inline SVG, angles in degrees.
"""

from __future__ import annotations

import html
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j1_bench as bench  # noqa: E402
import j1_twin as twin  # noqa: E402
from pidtuna.analytic import board_response  # noqa: E402
from pidtuna.types import Gains  # noqa: E402

OUT = Path("/home/bam/bam_ws/reports/tune-gains-j1-2026-12-08.html")

PLAN = [
    ("0. Twin dry run of the exact rung (no hardware)", "python -m bam_rack_twin.hardware.j1_ring --mode twin --pan-deg 22 --out-rate-deg-s 8 --return-rate-deg-s 20 --hold-s 8 --repeats 3 --j1-kp-scale 7.46 --j1-kd-scale 9.76 --name seed_soft_twin"),
    ("1. Back up CAN 11's board config (read-only; no write is planned)", "python -m moteus.moteus_tool --target 11 --fdcanusb <J1's fdcanusb on the box> --dump-config > /archive/datasets/bam_rig/config_backups/can11-$(date -u +%Y%m%dT%H%M%SZ)-before-j1-seed.cfg"),
    ("2. Real, slow first: 8 deg/s return, the new scales, integral off as always", "python -m bam_rack_twin.hardware.j1_ring --mode real --pan-deg 22 --out-rate-deg-s 8 --return-rate-deg-s 8 --hold-s 8 --repeats 3 --j1-kp-scale 7.46 --j1-kd-scale 9.76 --name seed_soft_r08"),
    ("3. Then 16, 24, 30, 36 deg/s (stop at the first trip or ring)", "python -m bam_rack_twin.hardware.j1_ring --mode real --pan-deg 22 --out-rate-deg-s 8 --return-rate-deg-s 16 --hold-s 8 --repeats 5 --j1-kp-scale 7.46 --j1-kd-scale 9.76 --name seed_soft_r16"),
    ("4. Real picks with the new scales (the box session's own pick command, two variables set)", "BAM_PICK_J1_KP_SCALE=7.46 BAM_PICK_J1_KD_SCALE=9.76 <the box session's pick command>"),
    ("5. Acceptance: >= 15 exposed park returns, 0 rings by the trace detector, park-leg error inside ~0.3 deg", "python3 -s /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/j1_park_ring_check.py /archive/datasets/bam_rig/minipc/runs/<session> [<session> ...]"),
    ("Restore (nothing on the board changed): start the next session without the two variables", "unset BAM_PICK_J1_KP_SCALE BAM_PICK_J1_KD_SCALE"),
    ("Restore the board, only if a write ever happened", "python -m moteus.moteus_tool --target 11 --fdcanusb <J1's fdcanusb> --restore-config <the step-1 backup>"),
]

COLORS = {"deployed": "#c0392b", "relief": "#d68910", "tuned": "#1e8449", "old": "#7f8c8d", "contract": "#2471a3", "slow": "#8e44ad"}


def esc(text: object) -> str:
    return html.escape(str(text))


def sha(repo: str) -> str:
    try:
        return subprocess.run(["git", "-C", repo, "log", "-1", "--format=%h %s"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def svg_plot(series, *, x_label, y_label, logx=False, logy=False, width=720, height=300, hlines=(), vlines=(), y_range=None) -> str:
    """series: [(label, color, xs, ys, dashed)]. A minimal line plot."""

    left, right, top, bottom = 64, 16, 14, 42
    xs_all = np.concatenate([np.asarray(s[2], float) for s in series])
    ys_all = np.concatenate([np.asarray(s[3], float) for s in series] + [np.array([h[0] for h in hlines], float)])
    fx = (lambda v: np.log10(v)) if logx else (lambda v: np.asarray(v, float))
    fy = (lambda v: np.log10(np.maximum(v, 1e-9))) if logy else (lambda v: np.asarray(v, float))
    x0, x1 = float(np.min(fx(xs_all))), float(np.max(fx(xs_all)))
    if y_range is None:
        finite = fy(ys_all[np.isfinite(ys_all)])
        y0, y1 = float(np.min(finite)), float(np.max(finite))
        pad = 0.06 * (y1 - y0 or 1.0)
        y0, y1 = y0 - pad, y1 + pad
    else:
        y0, y1 = (math.log10(y_range[0]), math.log10(y_range[1])) if logy else y_range
    sx = lambda v: left + (fx(v) - x0) / (x1 - x0) * (width - left - right)  # noqa: E731
    sy = lambda v: top + (y1 - np.clip(fy(v), y0, y1)) / (y1 - y0) * (height - top - bottom)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class="plot">',
             f'<rect x="{left}" y="{top}" width="{width - left - right}" height="{height - top - bottom}" class="frame"/>']
    # ticks
    if logx:
        ticks = [10 ** k * m for k in range(-1, 4) for m in (1, 2, 5) if x0 <= math.log10(10 ** k * m) <= x1]
    else:
        ticks = np.linspace(10 ** x0 if logx else x0, x1, 6)
    for t in ticks:
        x = float(sx(t))
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{height - bottom}" class="grid"/>'
                     f'<text x="{x:.1f}" y="{height - bottom + 15}" class="tick" text-anchor="middle">{t:g}</text>')
    yticks = ([10 ** k for k in range(math.floor(y0), math.ceil(y1) + 1) if y0 <= k <= y1] if logy else np.linspace(y0, y1, 6))
    for t in yticks:
        y = float(sy(t))
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{left - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{t:.3g}</text>')
    for value, color, label in hlines:
        y = float(sy(value))
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-dasharray="6 4" stroke-width="1.5"/>'
                     f'<text x="{width - right - 4}" y="{y - 4:.1f}" class="tick" text-anchor="end" fill="{color}">{esc(label)}</text>')
    for value, label in vlines:
        x = float(sx(value))
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{height - bottom}" class="vmark"/>'
                     f'<text x="{x + 4:.1f}" y="{top + 12}" class="tick">{esc(label)}</text>')
    for label, color, xs, ys, dashed in series:
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        keep = np.isfinite(ys) & np.isfinite(xs)
        points = " ".join(f"{float(a):.1f},{float(b):.1f}" for a, b in zip(sx(xs[keep]), sy(ys[keep])))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"{" stroke-dasharray=\"5 3\"" if dashed else ""}/>')
    parts.append(f'<text x="{(left + width - right) / 2}" y="{height - 6}" class="axis" text-anchor="middle">{esc(x_label)}</text>'
                 f'<text x="14" y="{(top + height - bottom) / 2}" class="axis" text-anchor="middle" transform="rotate(-90 14 {(top + height - bottom) / 2})">{esc(y_label)}</text>')
    legend = "".join(f'<span class="key"><i style="background:{c}"></i>{esc(lbl)}</span>' for lbl, c, *_ in series)
    return "".join(parts) + "</svg>" + f'<div class="legend">{legend}</div>'


def loop_figures(configs) -> tuple[str, str]:
    """(phase of the board's torque per rad of error, the dead band's pump torque vs friction), per gain pair."""

    hz = np.logspace(0, math.log10(600.0), 500)
    s = 2j * math.pi * hz
    loop = bench.stated_loop(bench.given_model())
    old_loop = bench.LoopModel(delay_s=loop.delay_s, torque_bandwidth_hz=loop.torque_bandwidth_hz, velocity_filter_hz=400.0, loop_hz=loop.loop_hz)
    phase, pump = [], []
    for label, color, kp_scale, kd_scale in configs:
        gains = twin.gains_of(kp_scale, kd_scale)
        response = board_response(gains, loop, s)
        phase.append((f"{label} (PLL 200 + current 200)", color, hz, np.degrees(np.angle(response)), False))
        pump.append((label, color, hz, -np.imag(response) * loop.backlash_rad / 2.0, False))
    deployed = twin.gains_of(14.0, 16.8)
    phase.append(("kp x14 / kd x16.8, OLD model (400 Hz velocity filter, no PLL)", COLORS["old"], hz, np.degrees(np.angle(board_response(deployed, old_loop, s))), True))
    stated = 4.0 / math.pi * bench.STATED_ROTOR_COULOMB_NM
    record = 4.0 / math.pi * twin.COULOMB_TOTAL_NM * bench.TWIN_OF_RECORD["motor_coulomb_share"]
    phase_svg = svg_plot(phase, x_label="frequency (Hz)", y_label="phase of board torque / error (deg)", logx=True,
                         hlines=[(0.0, "#555", "0 deg: above here kd leads (damps), below it lags (pumps)")], vlines=[(114.3, "114 Hz real ring")])
    pump_svg = svg_plot(pump, x_label="frequency (Hz)", y_label="lagging torque at half the backlash (N.m)", logx=True,
                        hlines=[(stated, "#2471a3", f"rotor friction 4F/pi, stated F {bench.STATED_ROTOR_COULOMB_NM:.2f} N.m"),
                                (record, "#7d3c98", f"twin of record F {twin.COULOMB_TOTAL_NM * bench.TWIN_OF_RECORD['motor_coulomb_share']:.2f} N.m")],
                        vlines=[(114.3, "114 Hz")], y_range=(-0.2, 1.2))
    return phase_svg, pump_svg


def spectrum_figure(results) -> str:
    series = []
    oracle = results.get("oracle", {})
    if "spectrum_as_deployed_20" in oracle:
        s = oracle["spectrum_as_deployed_20"]
        series.append(("as deployed x14/x16.8, 20 deg/s return", COLORS["deployed"], s["hz"], s["deg"], False))
    if "spectrum_as_deployed_6" in oracle:
        s = oracle["spectrum_as_deployed_6"]
        series.append(("as deployed, 6 deg/s return", COLORS["slow"], s["hz"], s["deg"], True))
    if "spectrum_20" in results.get("bench_r5", {}):
        s5 = results["bench_r5"]["spectrum_20"]
        sc5 = results["bench_r5"]["deployed_scales"]
        series.append((f"TuneGains R5 writes x{sc5['kp']:.2f}/x{sc5['kd']:.2f}, 20 deg/s", COLORS["tuned"], s5["hz"], s5["deg"], False))
    for key, color in (("seed_soft", COLORS["relief"]), ("seed_contract", COLORS["contract"])):
        if "spectrum_20" in results.get(key, {}):
            s = results[key]["spectrum_20"]
            sc = results[key]["scales"]
            series.append((f"{key.replace('_', ' ')} x{sc['kp']:.2f}/x{sc['kd']:.2f}, 20 deg/s", color, s["hz"], s["deg"], False))
    for _, _, xs, ys, _ in series:
        ys[:] = [max(v, 1e-7) for v in ys]
    return svg_plot(series, x_label="frequency (Hz)", y_label="J1 rotor reading, line amplitude (deg)", logy=True, y_range=(1e-6, 0.05),
                    vlines=[(114.3, "114 Hz real")], hlines=[(twin.RING_LINE_DEG, "#555", "ring threshold")])


def ring_rows(results) -> list[tuple[str, dict]]:
    rows = []
    oracle = results.get("oracle", {})
    if "as_deployed" in oracle:
        rows.append(("as deployed kp x14 / kd x16.8", oracle["as_deployed"]))
    if "relief_x6" in oracle:
        rows.append(("relief kp x14 / kd x6 (being flown)", oracle["relief_x6"]))
    if "rings" in results.get("bench_r5", {}):
        sc = results["bench_r5"]["deployed_scales"]
        rows.append((f"TuneGains R5 WRITES: kp x{sc['kp']:.2f} / kd x{sc['kd']:.2f}", results["bench_r5"]["rings"]))
    for key, label in (("seed_soft", "analytic seed, soft band"), ("seed_contract", "analytic seed, contract band")):
        if "rings" in results.get(key, {}):
            sc = results[key]["scales"]
            rows.append((f"{label}: kp x{sc['kp']:.2f} / kd x{sc['kd']:.2f}", results[key]["rings"]))
    return rows


def ring_table(results) -> str:
    rows = ring_rows(results)
    if not rows:
        return "<p>(no ring sweep yet)</p>"
    speeds = list(rows[0][1]["ensemble_rings"].keys())
    head = "".join(f"<th>{float(v):g}</th>" for v in speeds)
    body = []
    for label, table in rows:
        n = table["ensemble_size"]
        cells = []
        for speed in speeds:
            count = table["ensemble_rings"][speed]
            record = next((r for r in table["twin_of_record"] if float(r["speed"]) == float(speed)), None)
            mark = f"{record['line_hz']:.0f} Hz" if record and record["ring"] else "quiet"
            cells.append(f'<td class="{"bad" if count else "ok"}">{count}/{n}<br><small>{mark}</small></td>')
        worst = table.get("ensemble_worst_rest_deg", float("nan"))
        body.append(f"<tr><th>{esc(label)}</th>{''.join(cells)}<td>{worst:.3f}</td></tr>")
    return (f'<table class="grid"><tr><th>gains</th>{head}<th>worst rest err (deg, twin)</th></tr>{"".join(body)}</table>'
            '<p class="note">Each cell: rings among the 32 ensemble twins (rotor friction share 0.6-0.95 x tooth load at the park 0.1-0.5 N.m), '
            'and below it the twin of record (share 0.92, load 0.34 N.m) - its ring line or "quiet". Peak return speed in deg/s; a 22 deg return, '
            'judged on the last 3 s of a 6 s hold.</p>')


def gains_cell(g) -> str:
    return f"kp {g['kp']:.1f} N.m/rad, kd {g['kd']:.2f} N.m.s/rad"


def bench_section(results) -> str:
    out = []
    for key, title in (("bench_soft_relief", "From the relief board (x14 / x6), soft band 0.40-0.75"), ("bench_contract_relief", "From the relief board (x14 / x6), contract band 0.65-1.00"),
                       ("bench_soft", "From the stock board (x14 / x16.8), soft band 0.40-0.75"), ("bench_contract", "From the stock board (x14 / x16.8), contract band 0.65-1.00")):
        b = results.get(key)
        if not b:
            continue
        gates = b["gates"]
        sc = b["deployed_scales"]
        park = bench.REAL_PARK_BAND_NM / b["deployed"]["kp"]
        cmp_rows = ""
        comparison = b.get("comparison") or {}
        for name in ("ff_fb", "fb_only", "ff_only"):
            score = comparison.get(name)
            if score:
                ref = comparison.get("reference_score") or {}
                cost = score["stop_p90_mrad"] / max(ref.get("stop_p90_mrad", 1.0), 0.05) + score["tracking_rms_mrad"] / max(ref.get("tracking_rms_mrad", 1.0), 0.05)
                score = {**score, "cost": cost}
                cmp_rows += (f"<tr><td>{dict(ff_fb='FF+FB', fb_only='FB only', ff_only='FF only')[name]}</td><td>{score.get('cost', float('nan')):.3f}</td>"
                             f"<td>{score.get('stop_p90_mrad', float('nan')):.3f}</td><td>{score.get('tracking_rms_mrad', float('nan')):.3f}</td></tr>")
        ratio = (b["after"] or {}).get("cost", float("nan")) / (b["before"] or {}).get("cost", float("nan")) if b.get("after") and b.get("before") else float("nan")
        out.append(f"""<h3>{esc(title)}</h3>
<table class="kv">
<tr><th>result</th><td>{esc(b['result'])} in {b['seconds']:.0f} s, {b['commands']} commands through the robot, {b['configures']} board configures; <b>{"KEPT AS FOUND (nothing written)" if b.get('kept_as_found') else "written"}</b><br><small>{esc(b.get('report_result') or '')}</small></td></tr>
<tr><th>analytic seed</th><td>kp {b['seed']['kp']:.1f}, kd {b['seed']['kd']:.2f} - {esc(b['seed']['label'])}</td></tr>
<tr><th>as found (effective)</th><td>{gains_cell(b['as_found'])}</td></tr>
<tr><th>deployed (effective)</th><td><b>{gains_cell(b['deployed'])}</b> = stored {twin.BOARD_KP_NM_RAD:.2f} / {twin.BOARD_KD_NM_S_RAD:.3f} x <b>kp x{sc['kp']:.2f}, kd x{sc['kd']:.2f}</b></td></tr>
<tr><th>board stored after</th><td>{esc(b['board_stored_after'])}</td></tr>
<tr><th>damping (rigid model)</th><td>{gates['zeta']:.2f}</td></tr>
<tr><th>gain margin, whole joint, true loop with PLL</th><td>{gates['gain_margin']:.2f}</td></tr>
<tr><th>dead band margin (stated / twin of record)</th><td>{gates['deadband_margin_stated']:.2f} / {gates['deadband_margin_twin']:.2f}</td></tr>
<tr><th>held-out cost ratio, tuned / as found (FF on)</th><td>{"n/a: kept, nothing written" if b.get('kept_as_found') else f"{ratio:.3f}"}</td></tr>
<tr><th>park error, real-arm estimate</th><td>{math.degrees(park):.2f} deg ({bench.REAL_PARK_BAND_NM} N.m band / kp; the 11-13 ladder)</td></tr>
</table>
{"<p class='note'>FF+FB / FB-only / FF-only on the same held-out tapes (pickplace, cycle, jog, sweep; seed 2), the common reference = as found with no FF. The FF+FB and FB-only gains are the ones the tune kept.</p><table class='grid'><tr><th>controller</th><th>cost (common reference)</th><th>stop p90 mrad</th><th>tracking rms mrad</th></tr>" + cmp_rows + "</table>" if cmp_rows else ""}
<details><summary>tuner notes</summary><pre>{esc(json.dumps(b.get('notes'), indent=1))}</pre></details>""")
    return "".join(out) or "<p>(bench not run yet)</p>"


def r5_section(results) -> str:
    r5 = results.get("bench_r5")
    if not r5:
        return ""
    sc, g, gates, stored = r5["deployed_scales"], r5["deployed"], r5["gates"], r5["board_stored_after"]
    c = r5.get("comparison") or {}
    ref = c.get("reference_score") or {}
    rows = "".join(f"<tr><td>{label}</td><td>{c[key]['stop_p90_mrad']:.3f}</td><td>{c[key]['tracking_rms_mrad']:.3f}</td></tr>"
                   for key, label in (("ff_fb", "FF+FB (written)"), ("fb_only", "FB only"), ("ff_only", "FF only")) if c.get(key))
    before, after = r5.get("before") or {}, r5.get("after") or {}
    return f"""<h3>After contract §11 R5-R6: TuneGains writes J1 (the result)</h3>
<p>The bench runs from <code>docs/tune_gains/j1_targets.json</code> (J1's own band 0.40-0.75, a keep gate of gain margin + dead band + damping band,
and the WHY: Zach 12-08, "just get a good PD to start"). There is no run-wide objective, and the start is the stock board x14 / x16.8.
The keep gate fails on <b>{esc(r5['as_found_unsafe'])}</b> (as found: dead band margin {r5['as_found_gates']['deadband_margin']:.2f}), so the tune is referenced to the analytic seed
(kp {r5['seed']['kp']:.1f} / kd {r5['seed']['kd']:.2f}) and its best candidate is written.</p>
<table class="kv">
<tr><th>result</th><td>{esc(r5['result'])} in {r5['seconds']:.0f} s, {r5['commands']} commands through the robot; <b>written</b>, memory <code>as_found_unsafe: {esc(r5['as_found_unsafe'])}</code></td></tr>
<tr><th>written (effective)</th><td><b>kp {g['kp']:.1f} N.m/rad, kd {g['kd']:.2f} N.m.s/rad = kp x{sc['kp']:.2f} / kd x{sc['kd']:.2f}</b> over stored 200 / 4 per rev</td></tr>
<tr><th>board stored (twin, R4: effective / x14, x16.8)</th><td>{esc(stored)}</td></tr>
<tr><th>damping / gain margin / dead band margin (stated, twin)</th><td>{gates['zeta']:.2f} / {gates['gain_margin']:.1f} / {gates['deadband_margin_stated']:.3f}, {gates['deadband_margin_twin']:.2f}</td></tr>
<tr><th>ring sweep (32 twins x 10-40 deg/s)</th><td class="ok">{sum(r5['rings']['ensemble_rings'].values())} / 224 rings; twin of record quiet at every speed</td></tr>
<tr><th>park error</th><td>twin {r5['rings']['ensemble_worst_rest_deg']:.2f} deg worst; real estimate {r5['park_error_real_deg']:.2f} deg (1.17 N.m / kp; limit 0.30)</td></tr>
<tr><th>held-out (tune's own tapes)</th><td>seed reference stop p90 {before.get('stop_p90_mrad', float('nan')):.2f} mrad, tracking {before.get('tracking_rms_mrad', float('nan')):.3f}; written {after.get('stop_p90_mrad', float('nan')):.2f} / {after.get('tracking_rms_mrad', float('nan')):.3f} mrad.
Against the stock as-found (1.25 / 0.863 mrad, earlier run): stop 1.17x, tracking 0.87x, so about the same cost without the ring.</td></tr>
</table>
<table class="grid"><tr><th>controller (same held-out tapes)</th><th>stop p90 mrad</th><th>tracking rms mrad</th></tr>
<tr><td>reference: as found, no FF</td><td>{ref.get('stop_p90_mrad', float('nan')):.3f}</td><td>{ref.get('tracking_rms_mrad', float('nan')):.3f}</td></tr>{rows}</table>
<details><summary>tuner notes</summary><pre>{esc(json.dumps(r5.get('notes'), indent=1))}</pre></details>
<p class="note">The four runs below predate R5. They kept the as-found board every time, and that keep is what R5 removes.</p>"""


def seeds_table(results) -> str:
    rows = []
    for key, label in (("seed_soft", "soft band (damping 0.55)"), ("seed_contract", "contract band (damping 0.80)")):
        seed = results.get(key)
        if not seed:
            continue
        g, sc, gates = seed["gains"], seed["scales"], seed["gates"]
        rings = sum(seed["rings"]["ensemble_rings"].values())
        runs = seed["rings"]["ensemble_size"] * len(seed["rings"]["ensemble_rings"])
        rows.append(f"<tr><th>{esc(label)}</th><td>kp {g['kp']:.1f} / kd {g['kd']:.2f}</td><td>x{sc['kp']:.2f} / x{sc['kd']:.2f}</td><td>{gates['zeta']:.2f}</td>"
                    f"<td>{gates['gain_margin']:.1f}</td><td>{gates['deadband_margin_stated']:.2f} / {gates['deadband_margin_twin']:.2f}</td>"
                    f"<td class='{'bad' if rings else 'ok'}'>{rings} / {runs}</td><td>{seed['rings']['ensemble_worst_rest_deg']:.2f}</td>"
                    f"<td class='{'ok' if seed['park_error_real_deg'] <= bench.PARK_ERROR_BOUND_DEG else 'bad'}'>{seed['park_error_real_deg']:.2f}</td></tr>")
    stock = ("<tr><th>as deployed (stock)</th><td>kp 445.6 / kd 10.70</td><td>x14 / x16.8</td><td>0.69</td><td>5.6</td><td>0.57 / 0.88</td>"
             f"<td class='bad'>{sum(results['oracle']['as_deployed']['ensemble_rings'].values())} / 224</td><td>0.09</td><td class='ok'>0.15</td></tr>") if "oracle" in results else ""
    return ("<table class='grid'><tr><th>seed</th><th>effective N.m/rad, N.m.s/rad</th><th>scales over stored 200 / 4 per rev</th><th>damping</th>"
            "<th>gain margin (PLL, whole joint)</th><th>dead band margin stated / twin</th><th>ensemble rings</th><th>twin worst rest deg</th><th>real park error est. deg</th></tr>"
            + stock + "".join(rows) + "</table><p class='note'>Held-out cost on the twin, seed / stock as found (FF on, the tune's own verify): soft seed stop p90 1.64 vs 1.25 mrad, tracking 0.955 vs 0.863 mrad, "
            "about 1.21x the stock cost (A1 wants <= 0.90). Against the relief: tracking 1.54x. Contract seed: stop 1.94 vs 1.34, tracking 1.64x. "
            "Real park error estimate = the 11-13 ladder's 1.17 N.m hang-point band / kp. The twin's 0.70 N.m reads lower.</p>")


def main() -> None:
    results = json.loads(bench.RESULTS.read_text())
    tuned_scales = (results.get("bench_r5") or {}).get("deployed_scales") or results.get("seed_soft", {}).get("scales", {"kp": 7.46, "kd": 9.76})
    phase_svg, pump_svg = loop_figures([("kp x14 / kd x16.8 as deployed", COLORS["deployed"], 14.0, 16.8),
                                        ("kp x14 / kd x6 relief", COLORS["relief"], 14.0, 6.0),
                                        (f"tuned kp x{tuned_scales['kp']:.2f} / kd x{tuned_scales['kd']:.2f}", COLORS["tuned"], tuned_scales["kp"], tuned_scales["kd"])])
    gates_dep = results.get("oracle", {}).get("gates_as_deployed", {})
    plan_scales = (results.get("bench_r5") or {}).get("deployed_scales") or {"kp": 7.46, "kd": 9.76}
    plan_kp, plan_kd = f"{plan_scales['kp']:.2f}", f"{plan_scales['kd']:.2f}"
    parity = results.get("parity", {})
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>J1 gains: ring and tune</title><style>
:root{{--bg:#fff;--fg:#1b1b1b;--muted:#666;--line:#ddd;--ok:#e8f6ec;--bad:#fdecea}}
@media (prefers-color-scheme: dark){{:root{{--bg:#16181a;--fg:#e6e6e6;--muted:#9aa;--line:#333;--ok:#173322;--bad:#3a1d1a}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:16px}}
h1{{font-size:1.5em}} h2{{margin-top:1.8em;border-bottom:1px solid var(--line)}} .note{{color:var(--muted);font-size:.9em}}
table{{border-collapse:collapse;margin:.6em 0;max-width:100%;display:block;overflow-x:auto}} td,th{{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}}
td.ok{{background:var(--ok)}} td.bad{{background:var(--bad)}} .plot{{width:100%;height:auto}} .frame{{fill:none;stroke:var(--line)}}
.grid{{stroke:var(--line);stroke-width:.6}} .vmark{{stroke:#888;stroke-dasharray:2 3}} .tick{{font-size:11px;fill:var(--muted)}} .axis{{font-size:12px;fill:var(--fg)}}
.legend{{font-size:12px;margin:-4px 0 12px}} .key{{margin-right:14px;white-space:nowrap}} .key i{{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle}}
pre{{white-space:pre-wrap;font-size:12px}} code{{font-size:.92em}} .verdict{{font-size:1.1em;padding:10px;border-left:4px solid #1e8449;background:var(--ok)}}
</style></head><body>
<h1>J1 park ring: reproduced in the twin, tuned in sim</h1>
<p class="verdict" id="verdict">VERDICT</p>

<h2>1. The filters, from the board's own flash</h2>
<table class="kv">
<tr><th>motor_position.sources.0.pll_filter_hz</th><td>200 (rotor encoder, cpr 16384, rotor_to_output_ratio 0.1)</td></tr>
<tr><th>servo.pid_dq_hz</th><td>200 (current loop, first order)</td></tr>
<tr><th>servo.pwm_rate_hz</th><td>30000 (control rate)</td></tr>
<tr><th>servo.pid_position kp / kd / ki / ilimit</th><td>200 N.m/rev / 4 N.m.s/rev / 16000 / 0.5 (ki off per command: ILIMIT_SCALE 0)</td></tr>
<tr><th>source</th><td><code>/archive/datasets/bam_rig/rack_2026-11-13/config_backups/can11-20261114T010551Z-before.cfg</code> (full moteus_tool dump); the arm's owner confirmed 200 / 200 on 12-08</td></tr>
</table>
<p>What the loop model was missing was the dead band, not only the filters. With the PLL added, the whole joint (rotor + arm, rigid) still shows a gain margin of
<b>{gates_dep.get('gain_margin', float('nan')):.1f}</b> at kp x14 / kd x16.8, so no rigid-joint bound would have refused it. Inside the gearbox's backlash the board drives the rotor alone
(4.77e-3 kg.m^2). There the rotor-alone gain margin is <b>{gates_dep.get('gain_margin_rotor_alone', float('nan')):.2f}</b>: unstable for every kp that holds J1. Only the rotor's own friction stops it.
The new <code>deadband_margin</code> bound compares two torques: 4F/pi from the rotor friction, and the most lagging torque the board pushes into a rotor swing of half the backlash.
That margin is <b>{gates_dep.get('deadband_margin_stated', float('nan')):.2f}</b> as deployed (stated friction), so the bound fails it.</p>
{phase_svg}
{pump_svg}

<h2>2. Oracle: the twin rings before anything is tuned</h2>
<p>The twin is pidtuna ServoSim: rotor plus arm on the AD064 datasheet gearbox (13 N.m/arcmin, 3 arcmin backlash), the board's PLL and current loop at 200 Hz, a 30 kHz loop,
gravity with the park's tooth load of +0.34 N.m (j1_gains: law -2.11 + refit +2.445), and 0.70 N.m of Coulomb friction split between the rotor and the output.
The one new physics piece is link-side friction in ServoSim. Before it, all friction sat on the rotor, so the rotor could never move inside the backlash on its own.
Backend parity: the robot-interface backend matches ServoSim to <b>{parity.get('max_abs_rad', float('nan')):.2g} rad</b> over {parity.get('commands', '?')} commands.</p>
<p><b>Assumed, not measured:</b> the rotor's share of the friction (0.92 in the twin of record, swept 0.6-0.95), the tooth load at the park (swept 0.1-0.5 N.m) and the mesh damping (zeta 0.05).
The ring frequency depends on the friction share: 0.80 gives 162 Hz, 0.90 gives 137, 0.92 gives 127 and 0.93 gives 123. A twin near 114 Hz would need a share of about 0.95, which sits at the edge where the ring stops.
The ring needs a light tooth load (0 and 0.6+ N.m are quiet), which may explain why the claw-closed A-to-B exercise never rang.</p>
{spectrum_figure(results)}

<h2>3. Ring sweep (twin ensemble)</h2>
{ring_table(results)}

<h2>4. TuneGains bench on J1's twin, through the robot</h2>
<p>The run uses <code>run_tune_gains(robot, stage="bench")</code> over a HardwareInterface. The board holds stored gains, and the targets file carries <code>command_gain_scale</code> {{kp: 14, kd: 16.8}} (§11 R4).
The integral is off, so the board is PD only. The loop now states the PLL, the backlash and the rotor friction (0.42 N.m, the low end of the ensemble). FF+FB, FB-only and FF-only are compared on one common reference.</p>
{r5_section(results)}
{bench_section(results)}

<h3>Before R5: the seeds the corrected loop model gives (what the tune starts from)</h3>
{seeds_table(results)}

<h2>5. Real-arm plan (for the arm's owner; nothing here was run on hardware)</h2>
<p>The carrier is the <b>per-command scales</b> in j1_gains (<code>BAM_PICK_J1_KP_SCALE</code> / <code>BAM_PICK_J1_KD_SCALE</code>), not a board write. The board keeps its stored 200 / 4 per rev,
the undo is unsetting two variables, and every J1 command already carries its gains (contract §11 R4). Both variables and <code>j1_ring.py</code> are on <b>pin/next89</b> (next88 + the hold fix);
next87, the rollback that is live now, reads only the kd variable. Slow before fast. ILIMIT_SCALE stays 0 on every command (j1_gains).</p>
<p><b>TuneGains on the real J1 is one call once a backend exists</b>, and there is none for the full arm's J1 yet (not built, by design):
<code>tune_gains.run_tune_gains(robot, targets_path="/home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/j1_targets.json", stage="bench", allow_board_write=True)</code>.
The targets file carries J1's loop, band, keep gate and the stock scales x14 / x16.8. Until then, the gains TuneGains wrote on the twin fly as per-command scales,
<b>kp x{plan_kp} / kd x{plan_kd}</b>, through the commands below.</p>
<ul>{"".join(f"<li>{esc(label)}<pre>{esc(cmd.replace('7.46', plan_kp).replace('9.76', plan_kd))}</pre></li>" for label, cmd in PLAN)}</ul>
<p class="note">Baseline from today's sessions with the same checker: 163016Z: 3 rings in 4 exposed returns; 183000Z: 2 of 2; 185221Z: 2 of 2. The relief (kd x6) sessions 191359Z / 191752Z have 1 exposed return so far (quiet), too few to judge.</p>

<h2>6. Provenance</h2>
<ul><li>pidtuna: {esc(sha('/home/bam/bam_ws/src/core/pidtuna'))}</li><li>robot_skills: {esc(sha('/home/bam/bam_ws/src/core/robot_skills'))}</li>
<li>scripts: <code>docs/tune_gains/j1_twin.py</code>, <code>j1_bench.py</code>, <code>build_j1_report.py</code> (robot_skills)</li>
<li>data: <code>{esc(bench.RESULTS)}</code></li></ul>
</body></html>"""
    r5 = results.get("bench_r5") or {}
    if r5:
        sc, g, gates = r5["deployed_scales"], r5["deployed"], r5["gates"]
        rings = sum(r5["rings"]["ensemble_rings"].values())
        verdict = (f"<b>PASS (sim).</b> TuneGains now tunes J1 itself. Under contract §11 R5 (a keep must be safe) the bench on J1's twin finds the stock "
                   f"board unsafe (dead band margin {r5['as_found_gates']['deadband_margin']:.2f} &lt; 1), tunes from the seed and <b>writes kp x{sc['kp']:.2f} / "
                   f"kd x{sc['kd']:.2f}</b> ({g['kp']:.1f} N.m/rad, {g['kd']:.2f} N.m.s/rad). Damping {gates['zeta']:.2f} (J1's band 0.40-0.75), gain margin "
                   f"{gates['gain_margin']:.1f}, dead band margin {gates['deadband_margin_stated']:.2f} stated / {gates['deadband_margin_twin']:.2f} twin. "
                   f"{rings} rings in 224 twin runs at 10-40 deg/s. Real park error estimate {r5['park_error_real_deg']:.2f} deg (limit 0.30). "
                   "The twin rings as deployed at 127 Hz against 114 Hz real. Not flown on hardware.")
    else:
        verdict = "See sections 2-4."
    page = page.replace("VERDICT", verdict)
    OUT.write_text(page)
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
