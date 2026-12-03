"""Build reports/watchdog-recovery-2026-12-03.html: Recover's watchdog-reset branch, the sim proof, the gap it leaves.

Reads docs/watchdog_recovery_results.json (the four sim runs, written by pick_loop_agent's harness) and the viewer
crops in reports/media/watchdog-recovery-2026-12-03/. Writes one self-contained page.

    python3 /home/bam/robot_skills/docs/build_watchdog_recovery_report.py
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "watchdog_recovery_results.json"
MEDIA = ROOT / "reports" / "media" / "watchdog-recovery-2026-12-03"
OUT = Path("/home/bam/robot_skills/reports/watchdog-recovery-2026-12-03.html")


def image(name: str, alt: str) -> str:
    data = base64.b64encode((MEDIA / name).read_bytes()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{data}">'


def gap_bars(rows: list[dict]) -> str:
    """One horizontal bar per run: how long writes were refused, and the bound the test holds it to."""
    width, left, row_h = 640, 150, 34
    scale = (width - left - 20) / max(row["bound_ms"] for row in rows)
    parts = [f'<svg viewBox="0 0 {width} {row_h * len(rows) + 30}" role="img" aria-label="no-command gap per run">']
    for i, row in enumerate(rows):
        y = 10 + i * row_h
        parts.append(f'<text x="0" y="{y + 15}" class="lbl">{html.escape(label(row))}</text>')
        parts.append(f'<rect x="{left}" y="{y + 3}" width="{row["bound_ms"] * scale:.1f}" height="16" class="bound"/>')
        parts.append(f'<rect x="{left}" y="{y + 3}" width="{max(row["no_writes_ms"] * scale, 2):.1f}" height="16" class="gap"/>')
        parts.append(f'<text x="{left + row["no_writes_ms"] * scale + 6:.1f}" y="{y + 15}" class="val">'
                     f'{row["no_writes_ms"]:g} ms</text>')
    parts.append(f'<text x="{left}" y="{row_h * len(rows) + 24}" class="note">dark: writes refused (no command '
                 f'reached the arm) · light: the test\'s bound</text></svg>')
    return "".join(parts)


def label(row: dict) -> str:
    where = "while planning" if row["case"].startswith("planning") else "mid-carry"
    return f"{where}, {row['planning_hz']:g} Hz"


def main() -> None:
    rows = json.loads(RESULTS.read_text())
    table = "".join(
        f"<tr><td>{html.escape(label(r))}</td><td>{r['refused_periods']}</td><td>{r['no_writes_ms']:g} ms</td>"
        f"<td>{r['event_no_command_ms']:g} ms</td><td>{r['bound_ms']:g} ms</td><td>{html.escape(r['stop'])}</td></tr>"
        for r in rows)
    event = html.escape(json.dumps(rows[3]["event"], indent=1))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Watchdog auto-recovery</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e8;--gap:#2f6fdf;--bound:#dbe6fa;--ok:#1f8a4c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#ececf0;--mut:#9a9aa2;--line:#2c2c31;--gap:#6b9bff;--bound:#24314d;--ok:#4fc27e}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:24px 16px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:18px;margin:28px 0 8px}} .mut{{color:var(--mut)}}
img{{max-width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}}
svg{{width:100%;max-width:640px}} .lbl,.val,.note{{fill:var(--fg);font-size:12px}} .note{{fill:var(--mut)}}
.gap{{fill:var(--gap)}} .bound{{fill:var(--bound)}} pre{{background:var(--line);padding:10px;border-radius:6px;overflow:auto;font-size:12px}}
.verdict{{border-left:4px solid var(--ok);padding:8px 12px;background:color-mix(in srgb,var(--ok) 10%,transparent)}}
</style></head><body>
<h1>Watchdog trip → reset, log, pick on</h1>
<p class="mut">robot_skills <code>Recover</code> subtree · sim-proven in pick_loop_agent · 2026-12-03</p>
<p class="verdict"><b>A board watchdog trip is now reset by the tree in 2–50 ms and logged as one <code>watchdog_reset</code>
event; the loop then picks on.</b> Proven in sim only: the real arm still runs today's loop (bam_rack_twin
<code>repick</code>), not these trees.</p>

<h2>What changed in the tree</h2>
<p>Recover's first step is now a fallback. <b>ResetWatchdog</b> runs when the fault's reason is <code>watchdog</code>:
reset the tripped joints (the cell sends the board's stop), wait until the arm is held and writes are taken, then log the
event. Every other fault keeps the old order (<b>WaitThenClear</b>). The rest of Recover (spend the photo, settle the
hand, move to ready) is unchanged.</p>
{image("recover-watchdog-branch.png", "Recover's new watchdog branch in the btflow studio")}
<p class="mut">Drawn by the btflow studio from the live XML (<code>pnpm --dir /home/bam/beautiful-bt run studio:robot</code>, pick "Recover").</p>

<h2>Why the old order could not do it</h2>
<p>A real board watchdog <i>latches</i>: it refuses every command until one stop resets it. The old Recover waited
for writes to be taken <i>before</i> asking to clear, so on a latched board it waits forever and the arm just sits there.
The new sim test latches the watchdog the way the board does; on the old tree it failed with
<code>the watchdog latch was never reset: the arm would sit there</code>, and it passes on the new one.</p>

<h2>The gap in commands, per run</h2>
{gap_bars(rows)}
<table><tr><th>run</th><th>refused writes</th><th>no command taken</th><th>event's no_command_s</th><th>bound</th><th>run ended</th></tr>{table}</table>
<p class="mut">Each run has two objects. A watchdog is latched once, either at period 100 while planning or as the carry starts. Every run
ended on the empty tray with both objects in their bins, nothing in the hand, and no step on the first write after the
reset. The event's <code>no_command_s</code> runs until the recovery is confirmed, so it is up to one planning period
longer than the boards' own gap. That gap is what a diagnostics view shows as no command sent.</p>
<pre>{event}</pre>

<h2>Proof</h2>
<ul>
<li>pick_loop_agent <code>tests/test_bt_trees_stop.py::test_a_watchdog_trip_is_reset_logged_and_the_loop_picks_on</code>:
4 of 4 (while planning and mid-carry, planning at 500 Hz and 20 Hz). Red first on the old Recover.</li>
<li>robot_skills tree suites (<code>test_bt_trees</code>, <code>test_two_loops_split</code>,
<code>test_bt_subtree_scenarios</code>, <code>test_bt_trees_two_engines</code>): 309 passed, 41 xfailed (as before).</li>
</ul>

<h2>Not done</h2>
<ul>
<li>The real arm doesn't run these trees yet. Which route takes them below the belt gate is still Zach's decision
(2026-12-02). The rig's <code>clear</code> part, a board stop on the latched joints and then
<code>fivebar_plant.clear_trip()</code>, gets wired when that route lands. Note: <code>clear_trip</code>'s docstring still says a human looks first; Zach's Dec 3 ask overrides that for watchdog trips, so that line changes in the same step.</li>
<li>The trips' root cause is untouched: the route-clearance check runs in the process that feeds the motors. This change
only stops a trip from leaving the arm idle.</li>
</ul>
</body></html>
"""
    OUT.write_text(page)
    print(OUT)


if __name__ == "__main__":
    main()
