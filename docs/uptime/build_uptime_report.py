"""Build the living uptime report: reports/uptime-living.html.

Reads docs/uptime/fault_census.json (rebuild it first: runs.py -> census.py -> build.py, all in this folder) and, when
present, docs/uptime/recoveries.json (one row per fault kind: the tree recovery and its sim-proven time to recover).

WHY one living page (Zach, 2026-12-03: "monitor basically every single fault that the robot has ... add a recovery for
it ... achieve 99.9% uptime"): every 20-minute tick of the uptime loop rebuilds this same page, so the scoreboard and
what is covered sit in one place.

    python3 /home/bam/robot_skills/docs/uptime/build_uptime_report.py
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CENSUS = HERE / "fault_census.json"
RECOVERIES = HERE / "recoveries.json"
RESTARTS = HERE / "restart_overhead.json"
OUT = Path("/home/bam/robot_skills/reports/uptime-living.html")
GOAL_PCT = 99.9
# WHY (Zach, 2026-12-03 loop ask: "maximize both uptime and number of attempts"; KPI memory pick-attempts-per-minute-goal: 10/min).
ATTEMPTS_GOAL = 10


def esc(value) -> str:
    return html.escape(str(value))


def bars(kinds: list[dict], key: str) -> str:
    rows = [kind for kind in kinds if (kind.get(key) or 0) > 0][:14]
    if not rows:
        return "<p class='mut'>none</p>"
    top = max(kind[key] for kind in rows)
    left, width, row_h = 250, 760, 24
    out = [f'<svg viewBox="0 0 {width} {row_h * len(rows) + 8}" role="img" aria-label="downtime by fault kind">']
    for i, kind in enumerate(rows):
        y = 4 + i * row_h
        w = (width - left - 90) * kind[key] / top
        out.append(f'<text x="{left - 8}" y="{y + 14}" text-anchor="end" class="lbl">{esc(kind["id"])}</text>'
                   f'<rect x="{left}" y="{y + 3}" width="{max(w, 2):.1f}" height="15" class="bar"/>'
                   f'<text x="{left + w + 6:.1f}" y="{y + 14}" class="lbl">{kind[key] / 60:.0f} min</text>')
    return "".join(out) + "</svg>"


LEDGER = Path("/archive/datasets/bam_rig/pick_uptime/uptime.jsonl")


PULL_STATUS = Path("/archive/datasets/bam_rig/minipc/pull_status.json")
STALE_FEED_S = 30 * 60


def minipc_feed_age_s() -> float | None:
    """Seconds since the mini PC pull last succeeded (pull_status.json last_ok), None when unreadable."""
    try:
        return time.time() - float(json.loads(PULL_STATUS.read_text())["last_ok"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def elsewhere_banner(census: dict | None = None) -> str:
    """WHY (uptime loop 2026-12-06): since 2026-12-04T21:22Z the arm runs on the mini PC (cell-3lf70284). The workstation's
    ledger then logs up=false every 10 min. Since 2026-12-07 the census counts the mini PC's pulled runs, so the banner only
    stays when that feed is not being counted or is stale (pull_status.json last_ok older than 30 min)."""
    try:
        last = json.loads(LEDGER.read_text().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return ""
    pause = str(last.get("pause") or "")
    if "MINI PC" not in pause.upper():
        return ""
    age = minipc_feed_age_s()
    counted = bool(((census or {}).get("minipc") or {}).get("runs_total"))
    if counted and age is not None and age <= STALE_FEED_S:
        return ""
    why = ("The mini PC feed is stale (last successful pull " + (f"{age / 60:.0f} min ago" if age is not None else "unknown")
           + ", limit 30 min), so the numbers above may miss its latest runs." if counted
           else "The census found no mini PC runs, so uptime and attempts above stop at the cutover and count the box's time as downtime.")
    return "<p class='warn'><b>Not fully measured since the cutover:</b> " + esc(pause) + " " + esc(why) + "</p>"


def minipc_section(census: dict) -> str:
    """Zero-attempt sessions of the mini PC (from its pulled runs): the box ends many sessions with 0 attempts (belt off)."""
    data = census.get("minipc") or {}
    rows = []
    for label, key in (("last 24 h", "24h"), ("last 7 days", "7d")):
        w = data.get(key) or {}
        if not w.get("sessions"):
            continue
        rows.append(f"<tr><td>{label}</td><td>{w['sessions']}</td><td>{w['zero_attempt']}</td><td>{w['zero_share_pct']:.0f} %</td>"
                    f"<td>{w['wall_s_zero_attempt'] / 3600:.1f} h of {w['wall_s_all'] / 3600:.1f} h</td><td>{w['attempts']}</td></tr>")
    if not rows:
        return ""
    return ("<h2>Mini PC: sessions with zero attempts</h2><p class='mut'>From the box's pulled runs "
            "(/archive/datasets/bam_rig/minipc/runs). A session counts when it ended in the window; zero means no cycle descended "
            "and closed the claw (its belt is off).</p><table><tr><th>window</th><th>sessions</th><th>0 attempts</th><th>share</th>"
            f"<th>session wall time in them</th><th>attempts</th></tr>{''.join(rows)}</table>")


LOOP_LOG = Path.home() / ".local/share/bam_rig_plans/pick_fast/coordinator/lift_drop_loop.log"


def zero_attempt_section() -> str:
    """Sessions that ended before their first attempt, per day (the loop log's RESULT lines).

    WHY (uptime loop 2026-12-04): 75 of 142 sessions since 12-02 made no attempt at all, each paying the full startup;
    for attempts/min that is a bigger loss than any single fault kind."""
    if not LOOP_LOG.exists():
        return ""
    days: dict[str, list[int]] = {}
    for line in LOOP_LOG.read_text(errors="replace").splitlines():
        if "RESULT:" not in line:
            continue
        day = line[:10]
        wall = line.rsplit("(wall ", 1)[-1].split(" ")[0] if "(wall " in line else "0"
        row = days.setdefault(day, [0, 0, 0])
        row[0] += 1
        if "of 0 cycles" in line:
            row[1] += 1
            row[2] += int(wall) if wall.isdigit() else 0
    rows = "".join(f"<tr><td>{esc(day)}</td><td>{n}</td><td>{zero}</td><td>{zero / n * 100:.0f} %</td><td>{wall / 60:.0f} min</td></tr>"
                   for day, (n, zero, wall) in sorted(days.items()))
    return ("<h2>Sessions that never made an attempt</h2><p class='mut'>Each still pays the whole session start; from the "
            "pick loop's own log.</p><table><tr><th>day (UTC)</th><th>sessions</th><th>with 0 attempts</th><th>share</th>"
            f"<th>wall time in them</th></tr>{rows}</table>")


def live_cell(live) -> str:
    """The real-arm proof for a recovery: its time and run, or why it did not recover (red-free: amber only)."""
    if not live:
        return "<span class='mut'>not seen yet</span>"
    took = live.get("recover_ms")
    head = (f"{took / 1000:.1f} s" if took >= 1000 else f"{took:g} ms") if took is not None else "<span class='warn'>not recovered</span>"
    return f"{head}<br><span class='mut'>{esc(live.get('run', ''))[-6:]} · {esc(live.get('what', ''))}</span>"


def restart_section() -> str:
    """Where the time between two sessions goes (restart_overhead.json): at 99.9 % one restart is the whole day's budget."""
    if not RESTARTS.exists():
        return ""
    data = json.loads(RESTARTS.read_text())
    cuts = "".join(f"<tr><td>{esc(cut.get('rank'))}</td><td>{esc(cut.get('name'))}</td><td>{esc(cut.get('saving_s_per_restart'))} s</td>"
                   f"<td>{esc(cut.get('owner', ''))}</td></tr>" for cut in data.get("cuts", []))
    return (f"<h2>Restart overhead: the time between two sessions</h2><p>{esc(data.get('headline', ''))}</p>"
            f"<table><tr><th>#</th><th>cut</th><th>saves per restart</th><th>owner</th></tr>{cuts}</table>")


def main() -> None:
    census = json.loads(CENSUS.read_text())
    recovered = json.loads(RECOVERIES.read_text()) if RECOVERIES.exists() else {}
    rows = recovered.get("rows", []) if isinstance(recovered, dict) else recovered
    recoveries = {row["kind"]: row for row in rows}
    stops = recovered.get("not_auto_recoverable", []) if isinstance(recovered, dict) else []
    kinds = sorted(census.get("kinds", []), key=lambda kind: -(kind.get("downtime_s_24h") or 0))
    up24, up7 = census.get("uptime_pct_24h"), census.get("uptime_pct_7d")
    budget_s = 86400 * (1 - GOAL_PCT / 100)
    table = []
    for kind in kinds:
        row = recoveries.get(kind["id"], {})
        status = row.get("status", "not covered")
        cls = {"sim_proven": "ok", "live": "ok"}.get(status, "warn" if status == "not covered" else "")
        times = row.get("recover_ms")
        recover = (f"{min(times.values()):g}–{max(times.values()):g} ms" if isinstance(times, dict) and times
                   else esc(times or ""))
        table.append(f"<tr><td>{esc(kind['id'])}</td><td>{kind.get('count_24h') if kind.get('count_24h') is not None else ''}</td>"
                     f"<td>{(kind.get('downtime_s_24h') or 0) / 60:.0f} min</td><td>{esc(kind.get('recovered_by') or '')}</td>"
                     f"<td class='{cls}'>{esc(status)}</td><td>{recover}</td><td>{live_cell(row.get('live'))}</td><td>{esc(row.get('tree_branch', ''))}</td></tr>")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Arm uptime</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e8;--bar:#2f6fdf;--ok:#1f8a4c;--warn:#b26a00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#ececf0;--mut:#9a9aa2;--line:#2c2c31;--bar:#6b9bff;--ok:#4fc27e;--warn:#e0a03a}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}}
h1{{font-size:24px;margin:0}} h2{{font-size:18px;margin:28px 0 8px}} .mut{{color:var(--mut)}}
.kpis{{display:flex;gap:28px;flex-wrap:wrap;margin:16px 0}} .kpi b{{font-size:30px;display:block}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left}}
svg{{width:100%}} .lbl{{fill:var(--fg);font-size:12px}} .bar{{fill:var(--bar)}} .ok{{color:var(--ok)}} .warn{{color:var(--warn)}}
</style></head><body>
<h1>Arm uptime: real picking time vs downtime</h1>
<p class="mut">Goal {GOAL_PCT} % (≤ {budget_s:.0f} s of downtime a day). Rebuilt each 20-min tick of the uptime loop. Census written {esc(census.get('written_utc', ''))}.</p>
<div class="kpis"><div class="kpi"><b>{up24} %</b>uptime, last 24 h</div><div class="kpi"><b>{up7} %</b>uptime, last 7 days</div>
<div class="kpi"><b>{census.get('attempts_24h')}</b>pick attempts, 24 h</div>
<div class="kpi"><b>{(census.get('attempts_24h') or 0) / 1440:.2f}</b>attempts per wall-minute, 24 h (goal {ATTEMPTS_GOAL})</div>
<div class="kpi"><b>{(census.get('attempts_24h') or 0) / max((census.get('picking_s_24h') or 0) / 60, 1e-9):.2f}</b>attempts per picking-minute, 24 h</div></div>
<p class="mut">Utilisation = uptime × attempts per picking-minute: both have to rise. Attempts per wall-minute is the product, the number the arm actually delivers.</p>
<p><b>Why it is low:</b> today every arm trip ends the pick session and a new one takes 10–20 min to start. At 99.9 % the whole
day's budget is about one and a half minutes, so each fault has to be recovered inside the running session in seconds.</p>
{elsewhere_banner(census)}
<h2>Downtime by kind, last 24 h</h2>{bars(kinds, 'downtime_s_24h')}
<h2>Every fault kind and its recovery</h2>
<table><tr><th>kind</th><th>count 24 h</th><th>downtime 24 h</th><th>recovered today by</th><th>tree recovery</th><th>sim time to recover</th><th>real arm</th><th>branch</th></tr>{''.join(table)}</table>
{minipc_section(census)}
{zero_attempt_section()}
{restart_section()}
<h2>What still ends a run on purpose</h2><p class="mut">The tree asks the cell to clear; these the cell refuses, and the run ends with its reason.</p><ul>{''.join(f"<li>{esc(item if isinstance(item, str) else (item.get('kind', '') + ': ' + item.get('why', item.get('when', ''))))}</li>" for item in stops)}</ul>
<h2>What the census could not measure</h2><ul>{''.join(f'<li>{esc(gap)}</li>' for gap in census.get('gaps', []))}</ul>
</body></html>
"""
    OUT.write_text(page)
    print(OUT)


if __name__ == "__main__":
    main()
