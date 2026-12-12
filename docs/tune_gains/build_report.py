"""Build reports/media/tune-gains-2026-12-02.html: TuneGains (the PD auto-tune as a behaviour-tree skill), its proof in sim, the
CAN 11 dress rehearsal before and after the fix, and what real deployment logs can and cannot say about the gains.

    python3 /home/bam/robot_skills/docs/tune_gains/build_report.py
    uv run --no-project --with playwright==1.64.1 python /home/bam/robot_skills/docs/tune_gains/build_report.py --hero --shots

The first form builds the page from what is on disk (stdlib + ffmpeg). `--hero` re-records the hero video from robot_bt's real
viewer page replaying the recorded TuneGains trace; `--shots` renders the finished page headlessly (desktop light/dark, phone) and
saves the screenshots beside it. Both need playwright (headless Chromium, never a window).

Where the numbers come from:
- docs/tune_gains/can11-rehearsal-2026-12-02.json (top level = the pre-fix run at 3e01bb0, `post_fix_33ac846` = the fixed skill),
  docs/tune_gains/heldout-2026-12-02.json (held-out checks W, C1-C4), docs/tune_gains/results-2026-12-02.json (real-logs check):
  read at build time.
- The acceptance-gate numbers (A1-A12) are in no committed file: the frozen ruler asserts bars, not values. GATES below holds the
  values the ruler's own helpers printed on 2026-12-02 after 33ac846 (A8: at 8c319e0, still green at HEAD), with that provenance.
- Pass counts: parsed from the test log given with --tests (default: the session's final run logs); shas: read live from git.

WHY a recorded replay of the real viewer as the hero, never a drawn animation (Zach's report rule): the video must show observed
behaviour. WHY degrees everywhere: Zach reads angles in degrees (feedback_angles_in_degrees); pidtuna's own notes keep their mrad
and get the degree value beside it, never silently rewritten (feedback_truthful_property_rendering). WHY pidtuna's notes are
labelled: on a keep they describe the REJECTED PD candidate, not the controller left on the board (the CAN 11 audit).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # this checkout of robot_skills
MAIN = Path("/home/bam/robot_skills")  # WHY: reports live in the MAIN checkout's reports/, even when built from a worktree
DOCS = ROOT / "docs" / "tune_gains"
MEDIA = MAIN / "reports" / "media"
OUT = MEDIA / "tune-gains-2026-12-02.html"
CAN11 = MEDIA / "tune-gains-can11-2026-12-02"
POST = CAN11 / "post_fix_33ac846"
REAL = MEDIA / "tune-gains-real-2026-12-02"
HERO = {ext: MEDIA / f"tune-gains-2026-12-02-hero.{ext}" for ext in ("webm", "mp4", "gif")}
SHOT = str(MEDIA / "tune-gains-2026-12-02-shot-{}.png")
VIEWER = POST / "viewer.html"  # robot_bt view --record post_fix_33ac846/bench/trace.jsonl (the deployment-envelope bench)
BT_SRC = Path("/home/bam/robot_behaviour_tree/src")
SCRATCH = Path("/tmp/claude-1000/-home-bam-bam-ws/0db3a55d-4e20-4d63-b4f6-f6f1a69e3208/scratchpad")
TEST_LOGS = [SCRATCH / "final_run2.log", SCRATCH / "final_run.log"]
PAGE_BUDGET = 1_900_000  # bytes: the desktop preview's ceiling for a media page

# The acceptance gates' measured values (see the module docstring). Printed by the ruler's own helpers (scratch
# tg/a2/test_a2_rest.py and tg/real/) on the frozen ruler: A1/A5/A6 at 18:03 after 33ac846, A9-A12 at 18:03, A8 at 15:37 (v1).
GATES = {
    "A1": {"cost_ratio": 0.2215, "regret": 0.0957, "damping": 0.812, "gain_margin": 9.85, "commands": 202_196},
    "A5": {"ff_only_mrad": 73.261, "fb_only_mrad": 4.999, "ff_fb_mrad": 1.744, "cost_ff_fb": 0.0463, "cost_fb_only": 0.1116},
    "A6": {"predicted": 0.6629, "live": 0.7550, "threshold": 0.8315, "bad_live": 1.8843},
    "A8": {"shoulder": (0.0402, 0.0569, 0.8232, 6.0768), "elbow": (0.0186, 0.0996, 0.8034, 3.4713)},
    "A9": {"commands": 249_783, "aborts": 0, "damping": 0.160},
    "A10": {"written": 0.4444, "reported": 0.4413, "pd_commands": 64_665, "as_found_commands": 12_591},
    "A11": {"ki": 2546.48, "ilimit": 1.0},
    "A12": {"stored": (305.372, 7.68543), "memory": (610.744, 15.3709), "scale": 2.0},
}

esc = html.escape


# ------------------------------------------------------------------------------------------------------------------ inputs
def load(name: str) -> dict:
    return json.loads((DOCS / name).read_text())


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def sha(ref: str) -> str:
    """`<code>` for a commit, its subject on hover; marked when the commit is not in this checkout."""
    full = git("rev-parse", "--short", f"{ref}^{{commit}}")
    if not full:
        return f'<code title="not in this checkout">{esc(ref)}?</code>'
    return f'<code title="{esc(git("log", "-1", "--format=%s", full))}">{esc(full)}</code>'


def test_counts() -> tuple[str, str]:
    """('198 passed, 45 xfailed in 231.61s', where the xfails are) from the newest test log that has a summary line."""
    summary, where = "", ""
    for log in TEST_LOGS:
        if not log.exists():
            continue
        text = log.read_text(errors="replace")
        lines = [ln.strip("= ") for ln in text.splitlines() if re.search(r"\d+ passed", ln)]
        if lines and not summary:
            summary = lines[-1]
        files = sorted({m.group(1) for m in re.finditer(r"^XFAIL (\S+?)::", text, re.M)})
        if files and not where:
            where = ", ".join(files)
    return summary or "(no test log found: run the command under 'Where it lives')", where


def deg(mrad: float) -> float:
    return math.degrees(mrad / 1000.0)


def with_degrees(note: str) -> str:
    """pidtuna's note as written, with each mrad value's degrees beside it (never rewritten)."""
    return re.sub(r"(\d+(?:\.\d+)?) mrad", lambda m: f"{m.group(1)} mrad [{deg(float(m.group(1))):.3g}°]", note)


# ------------------------------------------------------------------------------------------------------------------ media
def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def webp(png: Path, width: int = 1400, quality: int = 78) -> str:
    """A plot PNG as a WebP data URI (ffmpeg's libwebp), at most `width` px wide: the page has to stay under the preview's limit."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x.webp"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(png), "-vf", f"scale='min({width},iw)':-2", "-c:v", "libwebp",
                        "-quality", str(quality), "-compression_level", "6", str(out)], check=True)
        return data_uri(out, "image/webp")


def figure(png: Path, caption: str, alt: str, width: int = 1400) -> str:
    if not png.exists():
        return f'<p class="missing">Missing on disk: <code>{esc(str(png))}</code></p>'
    return (f'<figure class="plot"><img loading="lazy" src="{webp(png, width)}" alt="{esc(alt)}">'
            f"<figcaption>{caption}</figcaption></figure>")


def tree_svg(tree: str, collapse: tuple[str, ...] = ()) -> str:
    sys.path[:0] = [str(ROOT / "src"), str(BT_SRC)]
    from robot_behaviour_tree.tree_svg import render_svg  # robot_bt draws the tree; this page only places it

    return render_svg(ROOT / "src" / "robot_skills", tree, collapse=collapse)


# ------------------------------------------------------------------------------------------------------------------ charts
def chip(level: str, text: str) -> str:
    """A verdict chip: icon + word, colour never alone. good / warn / bad / info."""
    icon = {"good": "●", "warn": "▲", "bad": "■", "info": "○"}[level]
    return f'<span class="chip {level}"><i aria-hidden="true">{icon}</i>{esc(text)}</span>'


def log_x(value: float, lo: float, hi: float, x0: float, x1: float) -> float:
    value = min(max(value, lo), hi)
    return x0 + (math.log10(value) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0)


def responsive(draw, *args) -> str:
    """The same chart drawn twice: a wide layout, and a narrow one for phones (a fixed-size SVG either crops or shrinks its text)."""
    return (f'<div class="chartwrap"><div class="wide">{draw(*args, compact=False)}</div>'
            f'<div class="narrow">{draw(*args, compact=True)}</div></div>')


def ff_fb_chart(gates: dict, compact: bool = False) -> str:
    """A5 as dots on a log axis (degrees): one series, so no legend; values at the dots."""
    rows = [("FF only", "feed-forward, kp = kd = 0", deg(gates["ff_only_mrad"])),
            ("FB only", "tuned PD, no feed-forward", deg(gates["fb_only_mrad"])),
            ("FF + FB", "model feed-forward + tuned PD (deployed)", deg(gates["ff_fb_mrad"]))]
    lo, hi = 0.05, 10.0
    w, x0, x1 = (360, 74, 300) if compact else (640, 190, 600)
    top, step = 34, (40 if compact else 46)
    labelled = (0.1, 1, 10) if compact else (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10)
    h = top + step * len(rows) + 24
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Tracking error RMS in degrees, log scale: '
           + "; ".join(f"{name} {v:#.3g} degrees" for name, _, v in rows) + '">']
    for tick in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10):
        x = log_x(tick, lo, hi, x0, x1)
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 14}" y2="{h - 22}"/>')
        if tick in labelled:
            out.append(f'<text class="tick" x="{x:.1f}" y="{h - 6}" text-anchor="middle">{tick:g}°</text>')
    for i, (name, words, value) in enumerate(rows):
        y = top + step * i + 10
        x = log_x(value, lo, hi, x0, x1)
        times = value / rows[2][2]
        tip = f"{name}: tracking RMS {value:#.3g}° ({value * 60:.3g} arcmin) on the same held-out tapes" + (
            "" if i == 2 else f"; ×{times:.1f} the FF + FB error")
        sub = "" if compact else f'<text class="sub" x="0" y="{y + 13}">{esc(words)}</text>'
        out.append(f'<g data-tip="{esc(tip)}"><rect class="hit" x="0" y="{y - 20}" width="{w}" height="{step}"/>'
                   f'<text class="lbl" x="0" y="{y + (4 if compact else -2)}">{esc(name)}</text>{sub}'
                   f'<line class="stem" x1="{x0}" x2="{x:.1f}" y1="{y}" y2="{y}"/>'
                   f'<circle class="dot s1" cx="{x:.1f}" cy="{y}" r="6"/>'
                   f'<text class="val" x="{x + 11:.1f}" y="{y + 4}">{value:#.3g}°</text></g>')
    out.append(f'<text class="axis" x="{x1}" y="{top - 20}" text-anchor="end">tracking error RMS (log scale)</text></svg>')
    return "".join(out)


def round8_chart(per_tape: dict, compact: bool = False) -> str:
    """C1, held-out twin can11-r8e: predicted / real at 800 / 12 per designated held-out trajectory, tracking RMS vs stop p90."""
    lo, hi = 0.04, 3.0
    w, x0, x1 = (360, 82, 352) if compact else (640, 140, 620)
    top, step = 46, (24 if compact else 25)
    labelled = (0.05, 0.2, 1, 2) if compact else (0.05, 0.1, 0.2, 0.5, 1, 2)
    names = list(per_tape)
    h = top + step * len(names) + 30
    band = (log_x(0.8, lo, hi, x0, x1), log_x(1.2, lo, hi, x0, x1))
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Predicted over real ratio per held-out trajectory; '
           'tracking RMS mostly inside plus or minus 20 percent, stop p90 outside on all twelve">',
           f'<rect class="band" x="{band[0]:.1f}" y="{top - 12}" width="{band[1] - band[0]:.1f}" height="{step * len(names) + 4}"/>',
           f'<text class="tick" x="{(band[0] + band[1]) / 2:.1f}" y="{top - 16}" text-anchor="middle">±20 %</text>']
    for tick in (0.05, 0.1, 0.2, 0.5, 1, 2):
        x = log_x(tick, lo, hi, x0, x1)
        out.append(f'<line class="{"base" if tick == 1 else "grid"}" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 12}" y2="{h - 24}"/>')
        if tick in labelled:
            out.append(f'<text class="tick" x="{x:.1f}" y="{h - 8}" text-anchor="middle">×{tick:g}</text>')
    for i, name in enumerate(names):
        tape = per_tape[name]
        y = top + step * i
        speed, _, number = name.partition("_held_out_")
        label = f"speed ×{speed[1:]} · {number}"
        short = f"×{speed[1:]} · {number}"
        rms, stop = tape["rms"], tape["stop_p90"]
        tip = (f"{label}: tracking RMS predicted {rms['predicted']:.4f}° vs real {rms['real']:.4f}° (×{rms['ratio']:.2f}); "
               f"stop p90 predicted {stop['predicted']:.4f}° vs real {stop['real']:.4f}° (×{stop['ratio']:.2f})")
        xr, xs = log_x(rms["ratio"], lo, hi, x0, x1), log_x(stop["ratio"], lo, hi, x0, x1)
        d = 5.5
        out.append(f'<g data-tip="{esc(tip)}"><rect class="hit" x="0" y="{y - step / 2}" width="{w}" height="{step}"/>'
                   f'<text class="lbl small" x="0" y="{y + 4}">{esc(short if compact else label)}</text>'
                   f'<line class="grid" x1="{x0}" x2="{x1}" y1="{y}" y2="{y}"/>'
                   f'<path class="dot s2" d="M{xs:.1f},{y - d} L{xs + d:.1f},{y} L{xs:.1f},{y + d} L{xs - d:.1f},{y} Z"/>'
                   f'<circle class="dot s1" cx="{xr:.1f}" cy="{y}" r="5"/></g>')
    title = "predicted ÷ real at 800 / 12 (log)" if compact else "predicted ÷ real at 800 / 12 (log scale; 1 = exact)"
    out.append(f'<text class="axis" x="{x1}" y="{top - 30}" text-anchor="end">{title}</text></svg>')
    return "".join(out)


# ------------------------------------------------------------------------------------------------------------------ page
CSS = """
:root{color-scheme:light;--bg:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#6f6d68;--line:#e1e0d9;--axis:#c3c2b7;
--code:#f0efec;--s1:#2a78d6;--s2:#eb6834;--good:#0ca30c;--warn:#fab219;--bad:#d03b3b;--band:rgba(12,163,12,.10);--link:#1c5cab;
--verdict:#eef4fc;--held:#e7f3ec;--retro:#f6efe2}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;
--ink2:#c3c2b7;--muted:#9a988f;--line:#2c2c2a;--axis:#383835;--code:#232321;--s1:#3987e5;--s2:#d95926;--band:rgba(12,163,12,.16);
--link:#86b6ef;--verdict:#14202e;--held:#14261b;--retro:#2a2214}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#9a988f;--line:#2c2c2a;
--axis:#383835;--code:#232321;--s1:#3987e5;--s2:#d95926;--band:rgba(12,163,12,.16);--link:#86b6ef;--verdict:#14202e;--held:#14261b;
--retro:#2a2214}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg);margin:0}
main{max-width:1120px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:26px;line-height:1.2;margin:.2em 0 .1em}
h2{font-size:20px;margin:2.2em 0 .5em;padding-top:.6em;border-top:1px solid var(--line)}
h3{font-size:16px;margin:1.6em 0 .4em}
a{color:var(--link)}
p,li{max-width:78ch}
code{font:13px/1.4 ui-monospace,"SF Mono",Menlo,Consolas,monospace;background:var(--code);padding:1px 4px;border-radius:4px;
overflow-wrap:anywhere}
pre{font:13px/1.45 ui-monospace,"SF Mono",Menlo,Consolas,monospace;background:var(--code);padding:10px 12px;border-radius:6px;
overflow-x:auto;margin:.6em 0}
pre code{background:none;padding:0}
.meta{color:var(--muted);font-size:13px}
.verdict{background:var(--verdict);border-left:4px solid var(--s1);padding:12px 16px;border-radius:0 8px 8px 0;margin:1em 0}
.verdict>p{margin:.2em 0 .6em;font-size:16px;max-width:none}
.verdict ul{margin:.2em 0;padding-left:0;list-style:none}
.verdict li{margin:.45em 0;max-width:none}
.chip{display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:600;padding:1px 8px 1px 6px;border-radius:999px;
border:1px solid var(--line);background:var(--surface);color:var(--ink);white-space:nowrap;margin-right:6px;vertical-align:1px}
.chip i{font-style:normal;font-size:11px}
.chip.good i{color:var(--good)} .chip.warn i{color:var(--warn)} .chip.bad i{color:var(--bad)} .chip.info i{color:var(--muted)}
nav.toc{font-size:13px;color:var(--muted);margin:.8em 0 0}
nav.toc a{margin-right:12px;white-space:nowrap;display:inline-block}
.hero{margin:1em 0 .4em;background:var(--surface);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.hero video,.hero img{display:block;width:100%;height:auto;aspect-ratio:16/9;background:#fff}
figcaption,.cap{color:var(--ink2);font-size:13.5px;margin:.5em 0 0;max-width:none}
.hero+.cap{margin-top:.3em}
button.link{background:none;border:0;color:var(--link);font:inherit;font-size:13px;padding:0;cursor:pointer;text-decoration:underline}
.tree{overflow-x:auto;padding:8px;border:1px solid var(--line);border-radius:8px;background:#fff;margin:.6em 0}
.tree svg{max-width:none;display:block}
.scrollhint{color:var(--muted);font-size:12px;margin:.2em 0 0}
figure.plot{margin:1em 0}
figure.plot img{display:block;width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px}
.tw{overflow-x:auto;margin:.6em 0}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-top:1px solid var(--line);padding:7px 8px;vertical-align:top;text-align:left}
th{font-size:12.5px;color:var(--ink2);font-weight:600;border-top:0;border-bottom:1px solid var(--axis)}
td.num{font-variant-numeric:tabular-nums}
td:first-child{font-weight:600;white-space:nowrap}
table.cases td:first-child{white-space:normal;width:15%} table.cases td:nth-child(2){width:20%}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.card h3{margin-top:.2em}
.badge{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.04em;padding:1px 7px;border-radius:4px;
vertical-align:2px;margin-right:6px;border:1px solid var(--line);white-space:nowrap}
.badge.held{background:var(--held)} .badge.retro{background:var(--retro)}
section.held{border-left:4px solid var(--good);padding-left:14px}
section.retro{border-left:4px dashed var(--warn);padding-left:14px}
details{margin:.6em 0}
summary{cursor:pointer;color:var(--ink2);font-size:14px}
.notes li{font-size:13.5px;margin:.4em 0}
.notes q{quotes:none}
.decide .card{margin:.7em 0}
.decide .rec{margin:.3em 0}
.missing{color:var(--bad)}
.chartwrap{margin:.6em 0} .chartwrap .narrow{display:none}
svg.chart{width:100%;max-width:820px;height:auto;display:block;background:var(--surface);border:1px solid var(--line);border-radius:6px}
svg.chart text{fill:var(--ink2);font:12px system-ui,-apple-system,"Segoe UI",sans-serif}
svg.chart text.lbl{fill:var(--ink);font-weight:600;font-size:13px} svg.chart text.lbl.small{font-weight:500;font-size:12px}
svg.chart text.sub{fill:var(--muted);font-size:11px} svg.chart text.val{fill:var(--ink);font-weight:600}
svg.chart text.tick,svg.chart text.axis{fill:var(--muted);font-size:11px}
svg.chart .grid{stroke:var(--line);stroke-width:1} svg.chart .base{stroke:var(--axis);stroke-width:1.5}
svg.chart .stem{stroke:var(--axis);stroke-width:2}
svg.chart .band{fill:var(--band)}
svg.chart .dot{stroke:var(--surface);stroke-width:2} svg.chart .s1{fill:var(--s1)} svg.chart .s2{fill:var(--s2)}
svg.chart .hit{fill:transparent}
svg.chart g[data-tip]:hover .hit{fill:var(--line);opacity:.45}
.legend{display:flex;gap:16px;font-size:13px;color:var(--ink2);flex-wrap:wrap;margin:.3em 0}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:11px;height:11px;border-radius:50%;background:var(--s1)}
.sw.dia{border-radius:1px;transform:rotate(45deg);background:var(--s2);width:9px;height:9px}
.tip{position:fixed;z-index:9;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--axis);
border-radius:6px;padding:6px 9px;font-size:12.5px;max-width:340px;box-shadow:0 2px 10px rgba(0,0,0,.18);display:none}
@media (max-width:720px){
 body{font-size:15px} h1{font-size:22px} .two{grid-template-columns:1fr}
 table.stack thead{display:none}
 table.stack tr{display:block;border-top:1px solid var(--axis);padding:6px 0}
 table.stack td{display:block;border:0;padding:3px 0;white-space:normal}
 table.stack td[data-label]::before{content:attr(data-label);display:block;font-size:11.5px;color:var(--muted);font-weight:600}
 td:first-child{white-space:normal}
}
@media (max-width:600px){.chartwrap .wide{display:none} .chartwrap .narrow{display:block}}
"""

JS = """
(function(){
  const tip=document.createElement('div');tip.className='tip';document.body.appendChild(tip);
  let cur=null;
  document.addEventListener('pointerover',e=>{const t=e.target.closest&&e.target.closest('[data-tip]');cur=t;
    if(!t){tip.style.display='none';return}tip.textContent=t.dataset.tip;tip.style.display='block'});
  document.addEventListener('pointermove',e=>{if(!cur)return;const r=tip.getBoundingClientRect();
    let x=e.clientX+14,y=e.clientY+14;if(x+r.width>innerWidth-8)x=e.clientX-r.width-14;if(y+r.height>innerHeight-8)y=e.clientY-r.height-14;
    tip.style.left=Math.max(8,x)+'px';tip.style.top=Math.max(8,y)+'px'});
  const v=document.getElementById('hero');if(!v)return;
  const gif=()=>{const img=document.createElement('img');img.src=v.dataset.gif;img.alt=v.getAttribute('aria-label');img.id='hero';
    v.replaceWith(img);const b=document.getElementById('gifbtn');if(b)b.remove()};
  window.heroGif=gif;
  const can=v.canPlayType('video/webm; codecs="vp9"')||v.canPlayType('video/mp4; codecs="avc1.42E01E"');
  if(!can){gif();return}
  const last=v.querySelector('source:last-of-type');if(last)last.addEventListener('error',gif);
})();
"""


def build(tests_override: list[Path] | None = None) -> Path:
    if tests_override:
        TEST_LOGS[:] = tests_override
    rehearsal, heldout, reallogs = load("can11-rehearsal-2026-12-02.json"), load("heldout-2026-12-02.json"), load("results-2026-12-02.json")
    pre, post = rehearsal, rehearsal["post_fix_33ac846"]
    pre_dep, pre_con = pre["benches"]["deployment"], pre["benches"]["contract"]
    post_dep, post_con = post["benches"]["deployment"], post["benches"]["contract"]
    suite = pre["score"]["deployment_suite"]["controllers"]
    seed7 = pre["score"]["pidtuna_seed7"]["contract"]["controllers"]
    c1 = heldout["test_C"]["C1_round8"]["by_split"]
    c1_held = c1["held_out"]["held_out (12 designated trajectories)"]
    c1_retro = c1["retrospective"]["held_out (12 designated trajectories)"]
    case1a = reallogs["case_1a_prediction"]
    wrist = heldout["test_W"]["held_out"]["selector"]["joints"]
    c2 = heldout["test_C"]["C2_twin_only"]
    c2_dec = c2["scored_on_2026_12_02"]["candidates"]["trust region: wn x1.15, zeta 0.46"]
    tests, xfail_where = test_counts()

    head = git("rev-parse", "--short", "HEAD")
    origin = git("rev-parse", "--short", "origin/main")
    ahead = git("rev-list", "--count", "origin/main..HEAD") or "?"
    merge = git("log", "-1", "--merges", "--format=%h", "origin/main")
    notes_fix = git("log", "-1", "--format=%h", "-S", "tuner_notes", "--", "src/robot_skills/skills/tune_gains/bench.py")
    built = git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M", "HEAD")

    a1, a5, a6, a8, a9, a10, a11, a12 = (GATES[k] for k in ("A1", "A5", "A6", "A8", "A9", "A10", "A11", "A12"))
    ff_ratio = pre_con["comparison"]["cost_vs_reference"]
    best_dep = min(c["cost_vs_as_found"] for c in post_dep["best_pd_candidates"])
    best_con = min(c["cost_vs_as_found"] for c in post_con["best_pd_candidates"])
    stored = post_con["r4"]["stored_after"]
    claim = post["score"]["claim_check"]
    dep_env = post_dep["envelope"]

    def wrist_row(role: str) -> dict:
        joint = next(j for j in wrist.values() if j["role"] == role)
        before = joint["logged_r1"]["tracking_rms_deg"]
        after = heldout["test_W"]["real_r2"]["pidtuna_score_selector_window"][
            next(k for k, j in wrist.items() if j["role"] == role)]["tracking_rms_deg"]
        return {"kp": joint["deployed_r1_board"]["kp"], "kd": joint["deployed_r1_board"]["kd"], "fidelity": joint["fidelity"],
                "change": after / before - 1, "kp_ratio": joint["r2_step"]["kp_ratio"], "kd_ratio": joint["r2_step"]["kd_ratio"]}

    w = {role: wrist_row(role) for role in ("W1", "W2", "W3")}
    w_changes = " / ".join(f"{w[r]['change'] * 100:+.0f} %" for r in ("W1", "W2", "W3")).replace("-", "−")
    w_fid = sorted(round(w[r]["fidelity"] * 100) for r in w)
    runner_changes = " / ".join(f"{v * 100:+.0f} %" for v in
                                heldout["test_W"]["retrospective"]["real_change_tracking"].values()).replace("-", "−")

    # ---------------------------------------------------------------- hero
    if HERO["mp4"].exists() or HERO["webm"].exists():
        sources = "".join(f'<source src="{data_uri(HERO[ext], "video/" + ext)}" type="video/{ext}">'
                          for ext in ("webm", "mp4") if HERO[ext].exists())
        gif_attr = f' data-gif="{data_uri(HERO["gif"], "image/gif")}"' if HERO["gif"].exists() else ""
        hero = (f'<div class="hero"><video id="hero" autoplay muted loop playsinline controls preload="auto"{gif_attr} '
                f'aria-label="robot_bt viewer replaying the recorded TuneGains bench trace">{sources}</video></div>'
                '<p class="cap"><button class="link" id="gifbtn" onclick="heroGif()">Show the GIF instead</button></p>')
    else:
        hero = '<p class="missing">Hero video not recorded yet: run this builder with --hero.</p>'

    svgs = {"TuneGains": tree_svg("TuneGains", ("TuneGainsBench", "TuneGainsDeployed")),
            "TuneGainsBench": tree_svg("TuneGainsBench"), "TuneGainsDeployed": tree_svg("TuneGainsDeployed"),
            "EnsureGainsTuned": tree_svg("EnsureGainsTuned", ("TuneGains",))}

    pidtuna_notes = []
    for name, bench in (("deployment envelope", post_dep), ("contract envelope", post_con)):
        for note in bench["tune_notes"]:
            pidtuna_notes.append(f"<li><b>{esc(name)}:</b> <q>{esc(with_degrees(note))}</q></li>")

    held_rows = "".join(
        f'<tr><td data-label="Twin">{esc(t)}</td><td data-label="Seen the data?">{seen}</td>'
        f'<td data-label="Tracking RMS within ±20 %" class="num">{d["tapes_rms_within_20pct"]} of {d["tapes"]} (pooled ×{d["pooled_rms"]["ratio"]:.3f})</td>'
        f'<td data-label="Stop p90 within ±20 %" class="num">{d["tapes_stop_p90_within_20pct"]} of {d["tapes"]} (pooled ×{d["pooled_stop_p90"]["ratio"]:.2f})</td></tr>'
        for t, seen, d in ((c1["held_out"]["twin"], '<span class="badge held">HELD-OUT</span>adopted before round 8 was recorded', c1_held),
                           (c1["retrospective"]["twin"], '<span class="badge retro">RETROSPECTIVE</span>its selection saw these runs', c1_retro)))
    c1_all = c1["held_out"]["all 43"]

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TuneGains report</title>
<style>{CSS}</style></head><body><main>
<p class="meta">robot_skills · 2026-12-02 · built from {sha(head)} ({esc(built)}); origin/main @ {sha(origin)}{"" if ahead == "0" else f", local main {ahead} ahead"}</p>
<h1>TuneGains: the PID auto-tune as a skill you drop on a robot</h1>

<div class="verdict">
<p><b>PID auto-tune is now a behaviour-tree skill you drop on a robot (<code>TuneGains</code>, bench + deployed), verified in sim;
real logs back the model's tracking predictions, but the deployed stage said "stay" on every real dataset, including two archived real
improvements.</b></p>
<ul>
<li>{chip("good", "done")}<b>Question 1, finish the skill and verify it in sim.</b> All 12 acceptance gates green (A0–A6 and A8–A12; there
is no A7); the final test run: {esc(tests.split(" in ")[0])}. On CAN 11's own twin it now does the right thing: keeps 800 / 12
plus its hold integral (no PD gain beats it), writes nothing, and the board reads back what the report says.</li>
<li>{chip("warn", "partly")}<b>Question 2, real deployment data improves the PID.</b> With the model fixed, the twin predicts
<i>tracking</i> error on held-out real runs (CAN 11: {c1_held["tapes_rms_within_20pct"]} of {c1_held["tapes"]} within ±20 %), not
<i>stop</i> error ({c1_held["tapes_stop_p90_within_20pct"]} of {c1_held["tapes"]}). The selector is safe but conservative: it stayed
where kp ×2 was a real win on the wrist ({w_changes} tracking error) and on CAN 11 (400 / 8 → 800 / 12). No real run at a gain it
nominated yet.</li>
<li>{chip("info", "no hardware")}Nothing touched hardware: PID tuning on real actuators needs your word (Oct 25 rule).</li>
</ul>
<p style="font-size:14px;margin:.4em 0 0">Four calls are yours: <a href="#needs-you">D1–D4</a>, each with a recommendation; the defaults in
force are safe (it never writes a worse controller).</p>
</div>
<nav class="toc"><a href="#hero-sec">Replay</a><a href="#drop">Drop it on a robot</a><a href="#sim">Proof in sim</a><a href="#ff">FF / FB</a>
<a href="#can11">CAN 11 rehearsal</a><a href="#real">Real data</a><a href="#ideal">Ideal PID</a><a href="#needs-you">Needs you</a>
<a href="#decided">Decided for you</a><a href="#not-done">Not done</a><a href="#where">Where it lives</a></nav>

<h2 id="hero-sec">The skill running, replayed from its recorded trace</h2>
{hero}
<p class="cap"><b>What you are seeing:</b> robot_bt's own viewer (<code>python3 -m robot_behaviour_tree view</code>) replaying the recorded trace of one
real TuneGains run: stage <code>bench</code> on CAN 11's twin (can11-r18a) under the deployment's envelope (origin
{math.degrees(dep_env["origin_rad"]):.1f}°, travel {math.degrees(dep_env["travel_rad"]):.1f}°,
{math.degrees(dep_env["max_speed_rad_s"]):.0f}°/s), fixed skill {sha("33ac846")}. Each frame is one event of the trace. The clock jumps from 0
to {post_dep["seconds"] / 60:.0f} min ({post_dep["seconds"]:.0f} s) while <code>TuneOnTrajectories</code> runs: all
{post_dep["commands"]:,} commands happen inside that one tick. Then the backup, <code>WriteTheTunedGains</code> and
<code>RecordTheBench</code> succeed; on a keep the write is a no-op ({len(post_dep["gain_writes"])} gain writes, the board reads back as
found) and <code>IsBoardAtGains</code> confirms. The blackboard on the right ends with <code>pid_gains … "kept_as_found": true</code>.</p>

<h3>The trees</h3>
<p class="cap">→ Sequence (all in order) · ? Fallback (first that succeeds) · dashed = subtree, drawn folded here and in full below.
Green = condition, blue = action. Drawn by <code>robot_bt.tree_svg</code> from the XML in this repo at build time.</p>
<div class="tree">{svgs["TuneGains"]}</div>
<details><summary>TuneGainsBench, TuneGainsDeployed and EnsureGainsTuned (the bring-up form)</summary>
<h3>TuneGainsBench</h3><div class="tree">{svgs["TuneGainsBench"]}</div>
<h3>TuneGainsDeployed</h3><div class="tree">{svgs["TuneGainsDeployed"]}</div>
<h3>EnsureGainsTuned (tasks/): TuneGains at the bench, zero motion when memory already holds gains for this model</h3>
<div class="tree">{svgs["EnsureGainsTuned"]}</div>
</details>

<h2 id="drop">How to drop it on a robot</h2>
<pre><code>from robot_skills.skills.tune_gains import run_tune_gains

run = run_tune_gains(robot, targets_path="pid_targets.json", stage="bench")   # or stage="deployed", logs=[...]
run.result, run.report, run.state     # the new memory: pid_gains per joint, with provenance</code></pre>
<ul>
<li><b>One call or one tree.</b> <code>run_tune_gains(robot, targets_path=..., stage="bench"|"deployed", allow_board_write=...)</code>,
or tick <code>TuneGains</code> (port <code>stage</code>), or put <code>EnsureGainsTuned</code> in bring-up (zero motion when memory
already holds gains for this model).</li>
<li><b>In:</b> the targets file = the calibrated model, read-only, digest-checked before and after; optional
<code>command_gain_scale</code> (the runner's per-command scale; CAN 11: ×2.0).</li>
<li><b>Out:</b> memory <code>pid_gains</code> per joint with provenance (tier, model digest, data source, UTC stamp, ledger record), the
tier ledger, and the board write with a backup and an exact restore. A real board is written only with
<code>allow_board_write</code>.</li>
<li><b>Bench:</b> analytic seed from the model → pidtuna <code>tune</code> on trajectories played through the robot → held-out check;
FF only / FB only / FF + FB on the same held-out tapes.</li>
<li><b>Deployed:</b> no extra motion. Logs → one small checked step on a twin of the <i>given</i> model → a canary keeps it if the next
logs get at least half the predicted gain, else restores the backup.</li>
</ul>

<h2 id="sim">Proof in sim: the frozen acceptance gates</h2>
<p>{chip("good", "all 12 green")}{esc(tests)}. The 45 expected failures are all in <code>{esc(xfail_where or "test_bt_trees_two_engines.py")}</code>
(robot_bt's C++ stand-ins, a peer's fix pending), none in TuneGains. The gates were frozen before the build and the builder could not
edit them.</p>
<div class="tw"><table class="stack"><thead><tr><th>Gate</th><th>What it proves</th><th>Measured</th></tr></thead><tbody>
<tr><td data-label="Gate">A0 {chip("good", "met")}</td><td data-label="What it proves">The 4 trees and 10 leaves the contract names exist and build</td><td data-label="Measured">TuneGains, TuneGainsBench, TuneGainsDeployed, EnsureGainsTuned</td></tr>
<tr><td data-label="Gate">A1 {chip("good", "met")}</td><td data-label="What it proves">The bench tunes the pendulum from a detuned start, through the robot</td><td data-label="Measured" class="num">cost ratio {a1["cost_ratio"]} (bar ≤ 0.90) · regret {a1["regret"]} (≤ 0.15) · damping ζ {a1["damping"]} (band 0.65–1.0) · gain margin {a1["gain_margin"]} (≥ 2) · first candidate = the analytic seed · {a1["commands"]:,} commands through the robot</td></tr>
<tr><td data-label="Gate">A2 {chip("good", "met")}</td><td data-label="What it proves">The model is never touched, in either stage</td><td data-label="Measured">targets and description digests equal before and after; 0 model updates in the ledger</td></tr>
<tr><td data-label="Gate">A3 {chip("good", "met")}</td><td data-label="What it proves">Memory holds the gains; a second run moves nothing</td><td data-label="Measured" class="num">second run: 0 commands, 0 configures</td></tr>
<tr><td data-label="Gate">A4 {chip("good", "met")}</td><td data-label="What it proves">Board write, backup, exact restore; a real board refused without the flag</td><td data-label="Measured">board = memory after the bench, = backup exactly after restore; real backend refused before any configure or motion</td></tr>
<tr><td data-label="Gate">A5 {chip("good", "met")}</td><td data-label="What it proves">FF only / FB only / FF + FB on the same held-out tapes</td><td data-label="Measured" class="num">tracking RMS {deg(a5["ff_only_mrad"]):#.3g}° / {deg(a5["fb_only_mrad"]):#.3g}° / {deg(a5["ff_fb_mrad"]):#.3g}°; cost on a common reference FF + FB {a5["cost_ff_fb"]:.3f} vs FB only {a5["cost_fb_only"]:.3f}</td></tr>
<tr><td data-label="Gate">A6 {chip("good", "met")}</td><td data-label="What it proves">The deployed stage improves from logs; the canary keeps or rolls back</td><td data-label="Measured" class="num">predicted {a6["predicted"]:.3f}, live {a6["live"]:.3f} ≤ {a6["threshold"]:.3f} → kept; injected bad proposal {a6["bad_live"]:.3f} → rolled back exactly</td></tr>
<tr><td data-label="Gate">A8 {chip("good", "met")}</td><td data-label="What it proves">A1's gates per joint on a 2-DOF arm</td><td data-label="Measured" class="num">shoulder cost {a8["shoulder"][0]:.3f} · regret {a8["shoulder"][1]:.3f} · ζ {a8["shoulder"][2]:.2f} · margin {a8["shoulder"][3]:.1f}; elbow {a8["elbow"][0]:.3f} · {a8["elbow"][1]:.3f} · {a8["elbow"][2]:.2f} · {a8["elbow"][3]:.1f} <span class="meta">(values printed at v1, {sha("8c319e0")}; the gate is green at HEAD)</span></td></tr>
<tr><td data-label="Gate">A9 {chip("good", "met")}</td><td data-label="What it proves">Finishes under CAN 11's deployment envelope (origin {math.degrees(dep_env["origin_rad"]):.1f}°, travel {math.degrees(dep_env["travel_rad"]):.1f}°, {math.degrees(dep_env["max_speed_rad_s"]):.0f}°/s)</td><td data-label="Measured" class="num">SUCCESS, {a9["commands"]:,} commands, {a9["aborts"]} aborts; kept as found, with the note "fails the damping band (ζ {a9["damping"]:.2f} &lt; 0.65)" {chip("warn", "reported, not gated: D4")}</td></tr>
<tr><td data-label="Gate">A10 {chip("good", "met")}</td><td data-label="What it proves">The controller scored is the controller written (integrating board)</td><td data-label="Measured" class="num">board as written {a10["written"]} vs reported {a10["reported"]} ({(a10["written"] / a10["reported"] - 1) * 100:.1f} %, gate 5 %); integral off on all {a10["pd_commands"]:,} PD-candidate commands, on for all {a10["as_found_commands"]:,} as-found ones</td></tr>
<tr><td data-label="Gate">A11 {chip("good", "met")}</td><td data-label="What it proves">Kept means not written</td><td data-label="Measured" class="num">kp, kd, ki {a11["ki"]:.1f}, ilimit {a11["ilimit"]:.1f} read back as found</td></tr>
<tr><td data-label="Gate">A12 {chip("good", "met")}</td><td data-label="What it proves">The runner's ×{a12["scale"]:.0f} per-command gain scale</td><td data-label="Measured" class="num">board stores {a12["stored"][0]:.1f} / {a12["stored"][1]:.2f} = memory {a12["memory"][0]:.1f} / {a12["memory"][1]:.2f} ÷ {a12["scale"]:.0f}</td></tr>
</tbody></table></div>
<ul>
<li>The hidden truth differs from the given model (inertia +5 %, friction ×1.2, gravity +4 %, velocity noise the file does not state),
so nothing passes by construction.</li>
<li>The bars were reachable and set before the build: pidtuna alone, on the ruler's referee and without the skill, scored cost 0.18,
regret 0.071, ζ 0.82, gain margin ~10 (contract §9).</li>
</ul>

<h2 id="ff">FF only, FB only, FF + FB</h2>
<p>A5, the pendulum, same held-out tapes for all three. The model's feed-forward carries most of the torque; feedback closes the rest;
both together beat either alone (your two-degree-of-freedom design).</p>
{responsive(ff_fb_chart, a5)}
<p class="cap">FF only is {deg(a5["ff_only_mrad"]) / deg(a5["ff_fb_mrad"]):.0f}× the FF + FB error, FB only
{deg(a5["fb_only_mrad"]) / deg(a5["ff_fb_mrad"]):.1f}×. Hover a row for the numbers.</p>
<h3>On CAN 11's twin <span class="meta">(pre-fix run {sha("3e01bb0")}, contract envelope; the integral was ON in every run)</span></h3>
<div class="tw"><table><thead><tr><th>Controller</th><th>Cost vs the as-found without feed-forward</th></tr></thead><tbody>
<tr><td>FF only</td><td class="num">×{ff_ratio["ff_only"]:.2f}</td></tr>
<tr><td>FB only</td><td class="num">×{ff_ratio["fb_only"]:.2f}</td></tr>
<tr><td>FF + FB</td><td class="num">×{ff_ratio["ff_fb"]:.2f}</td></tr>
</tbody></table></div>

<h2 id="can11">The dress rehearsal on CAN 11's own twin (can11-r18a), before and after the fix</h2>
<p>The v1 ruler's pendulum had no integrator, a gentle envelope and no per-command gain scale. The deployment's own twin broke the skill
on all three; contract v1.1 (A9–A12, written before the fix) gated the repair.</p>
<div class="tw"><table class="stack"><thead><tr><th></th><th>Before ({sha("3e01bb0")})</th><th>After ({sha("33ac846")} + {sha("754b16d")}; run {sha("d7aa3a1")})</th></tr></thead><tbody>
<tr><td data-label="">Deployment envelope bench</td><td data-label="Before">{chip("bad", "failed")}FAILURE at {pre_dep["commands"]:,} commands: a 0.15 rad ({math.degrees(0.15):.1f}°) reference guard aborted the fast identification tape</td><td data-label="After">{chip("good", "finished")}SUCCESS, {post_dep["commands"]:,} commands, {post_dep["aborts"]} aborts, {post_dep["seconds"] / 60:.0f} min</td></tr>
<tr><td data-label="">Contract envelope bench</td><td data-label="Before">{chip("bad", "wrote worse")}tuned with the integral ON, then wrote PD (ilimit 0): kp {pre_con["deployed"]["kp"]:.1f} / kd {pre_con["deployed"]["kd"]:.2f}</td><td data-label="After">{chip("good", "finished")}SUCCESS, {post_con["commands"]:,} commands, {post_con["aborts"]} aborts, {post_con["seconds"] / 60:.0f} min</td></tr>
<tr><td data-label="">The controller left on the board</td><td data-label="Before">the written PD: ×{suite["ii_contract"]["cost_vs_first"]:.2f} worse than as found on the deployment suite, ×{seed7["ii_contract"]["cost_vs_i"]:.2f} on pidtuna's tapes; and the runner's ×2.0 per-command scale would have doubled what it stored</td><td data-label="After">kept as found: stored {stored["can11_hinge.kp_nm_rad"]:.2f} / {stored["can11_hinge.kd_nm_s_rad"]:.3f} SI (×2 = 800 / 12 on the board), ki {stored["can11_hinge.ki_nm_rad_s"]:.1f}, ilimit {stored["can11_hinge.ilimit_nm"]:.1f}; {len(post_con["gain_writes"])} gain writes, {post_con["integral_toggles"]} integral toggles; the board as left measures ×{claim["contract"]["measured_left_vs_reported_before"]:.3f} of what the report claims</td></tr>
<tr><td data-label="">The rejected PD candidate</td><td data-label="Before">(written, see above)</td><td data-label="After">best PD candidates ×{best_dep:.1f} (deployment) and ×{best_con:.2f} (contract) worse than as found, refused on stop error</td></tr>
<tr><td data-label="">Deployed stage on the {post["deployed"]["logs"]} real Dec 2 logs</td><td data-label="Before">stay</td><td data-label="After">{chip("info", "stay")}predicted ×{post["deployed"]["proposal"]["predicted_ratio"]:.1f}, with the note that a PD twin cannot reproduce an integrating board's logs (fidelity {post["deployed"]["proposal"]["fidelity"]:.2f})</td></tr>
</tbody></table></div>
<p>With the integral left on, the tuned kp / kd were ×{suite["iii_contract"]["cost_vs_first"]:.2f} on the deployment's own suite but
×{seed7["iii_contract"]["cost_vs_i"]:.2f} on pidtuna's tapes: a better PD loop on pidtuna's motions is not better on the deployment's
(that is D1).</p>
{figure(CAN11 / "tracking_error_vs_time.png", f"<b>Before ({sha('3e01bb0')}).</b> The written PD (blue, ii_contract) leaves a standing error at every hold: it was scored with the integral and written without it. Orange = its kp / kd with the integral left on.", "Pre-fix tracking error vs time, real log and three twin controllers")}
{figure(POST / "tune_candidates_kp_kd.png", "<b>After.</b> Every PD candidate (×) costs more than the as-found (★); reported = the board as left (kept as found, integral included).", "Post-fix tune candidates in kp-kd plane for both benches")}
{figure(POST / "scores.png", "<b>After.</b> The board as left on the deployment's 35-run held-out suite equals the as-found (×1.00); claimed and measured both ×1.000.", "Post-fix held-out suite scores and claimed vs measured")}
<details open><summary>pidtuna's notes from the fixed benches: about its <b>rejected PD candidate</b>, not the <b>controller left on the board</b></summary>
<p class="cap">On both benches the controller left on the board is the as-found 800 / 12 with its hold integral, kept, nothing written. These notes
are pidtuna's view of the PD (integral off) it would have output and refused. Since {sha(notes_fix) if notes_fix else "<i>(not committed when this page was built)</i>"}
the skill labels them this way in its own report. Values in mrad are pidtuna's; degrees in brackets are added here.</p>
<ul class="notes">{"".join(pidtuna_notes)}</ul>
<p class="cap">Deployed stage, the skill's own note: <q>{esc(post["deployed"]["report_notes"][0])}</q></p>
</details>

<h2 id="real">Real data: can deployment logs improve the gains?</h2>
<p class="legend"><span><span class="badge held">HELD-OUT</span>the twin or the selector was fixed before the data it is scored on</span>
<span><span class="badge retro">RETROSPECTIVE</span>the twin had seen this data</span></p>
<section class="held">
<h3><span class="badge held">HELD-OUT</span>6a. Can the fixed model predict a gain change? (twin check, no selector)</h3>
<p><b>CAN 11 round 8</b> (2026-11-17; only kp / kd changed: 400 / 8 → 800 / 12, ki 16000 and ilimit 0.5 on both). Predict 800 / 12 from
the 400 / 8 logs alone with twin can11-r8e, adopted before the session; score on the 12 designated held-out trajectories.</p>
<div class="legend"><span><i class="sw"></i>tracking RMS</span><span><i class="sw dia"></i>stop error p90</span><span>shaded = ±20 %</span></div>
{responsive(round8_chart, c1_held["per_tape"])}
<p class="cap">Tracking: {c1_held["tapes_rms_within_20pct"]} of 12 within ±20 %, pooled ×{c1_held["pooled_rms"]["ratio"]:.3f}. Stop error:
{c1_held["tapes_stop_p90_within_20pct"]} of 12, pooled ×{c1_held["pooled_stop_p90"]["ratio"]:.2f}. All 43 runs: tracking pooled ×{c1_all["pooled_rms"]["ratio"]:.3f}, stop pooled ×{c1_all["pooled_stop_p90"]["ratio"]:.2f}
(fails); {c1_all["tapes_rms_within_20pct"]} of {c1_all["tapes"]} tapes within ±20 % on tracking, {c1_all["tapes_stop_p90_within_20pct"]} on stop error.
Real 800 / 12 beat 400 / 8 on every tape.</p>
<div class="tw"><table class="stack"><thead><tr><th>Twin</th><th>Seen the data?</th><th>Tracking RMS within ±20 %</th><th>Stop p90 within ±20 %</th></tr></thead>
<tbody>{held_rows}</tbody></table></div>
<p><b>CAN 11 Nov 29 → Nov 30</b> (400 / 8 / ilimit 0.5 → 800 / 12 / ilimit 1.0: the integral changed too, so a twin check only; twin
can11-r18a, adopted 2026-11-18): tracking pooled ×{case1a["pooled_pred_over_real_rms"]:.3f}, {case1a["tapes_within_20pct"]} of
{case1a["tapes"]} tapes within ±20 %; stop error fails ({case1a["tapes_stop_p90_within_20pct"]} of {case1a["tapes"]}; the twin is about
10× too optimistic on the slow tapes).</p>
{figure(REAL / "predicted_vs_real_rms_per_tape.png", "Nov 29 → Nov 30: tracking predicted at 800 / 12 from the 400 / 8 logs alone (orange) vs the real 800 / 12 logs (blue); bottom: prediction error per tape against the ±20 % gate.", "Predicted vs real tracking RMS per tape, Nov 29 to Nov 30", 1200)}
<details><summary>Round 8 per tape, both twins (bars), and the repeats</summary>
{figure(REAL / "heldout_can11_round8.png", "Round 8: can11-r8e (held-out, dark) and can11-r18a (retrospective, grey); left of the dashed line the 12 designated held-out trajectories, right the repeated tapes.", "Round 8 per-tape prediction error, both twins", 1300)}
</details>
</section>

<section class="held">
<h3><span class="badge held">HELD-OUT</span>6b. The selector against the archived real improvements</h3>
<p>The deployed-stage selector, unchanged, run on the <i>earlier</i> logs only; its choice scored on what came next.</p>
<div class="tw"><table class="stack cases"><thead><tr><th>Case</th><th>What really happened</th><th>Selector's choice (earlier logs only)</th><th>Binding gate</th><th>Held-out score of its choice / candidate</th></tr></thead><tbody>
<tr><td data-label="Case">Wrist W1–W3, 2026-11-14 r1 → r2</td>
<td data-label="What really happened">Only kp / kd changed (kp ×2, kd ×1.41; plan byte-identical, commands and feed-forward bit-identical on every scored tick). Real tracking {w_changes} <span class="meta">(pidtuna's score on the selector's window; the runner's own score reads {runner_changes})</span></td>
<td data-label="Selector's choice">{chip("warn", "stay, missed a real win")}STAY on all three: {w["W1"]["kp"]:.0f} / {w["W1"]["kd"]:.2f}, {w["W2"]["kp"]:.0f} / {w["W2"]["kd"]:.2f}, {w["W3"]["kp"]:.0f} / {w["W3"]["kd"]:.2f}</td>
<td data-label="Binding gate">twin fidelity: the twin is {w_fid[0]}–{w_fid[-1]} % off r1's tracking, limit 30 %</td>
<td data-label="Held-out score">Gate lifted: a step wn ×1.15 (kp 102 / 198 / 198), the same direction as r2, twin-only. Twin prediction of r2: unscaled fails (runner twin J ×0.20, PID tuna m9 ×0.72); scaled by r1's own error passes (×1.11 / ×0.99)</td></tr>
<tr><td data-label="Case">CAN 11 round 8, from 400 / 8 (C4)</td>
<td data-label="What really happened">800 / 12 was better than 400 / 8 on every tape</td>
<td data-label="Selector's choice">{chip("warn", "stay, missed a real win")}STAY at 400 / 8, pre-registered in {sha("f1a9105")} before scoring in {sha("7a49a62")}</td>
<td data-label="Binding gate">min_improvement: the best candidate, 529 / 11.95, predicted ×0.910 vs the ×0.90 bar</td>
<td data-label="Held-out score">that declined candidate scores ×0.611 on the 12 held-out (twin-only); the real 800 / 12 cannot validate it (a different gain)</td></tr>
<tr><td data-label="Case">CAN 11 Nov 30 logs → Dec 2 (C2, twin-only)</td>
<td data-label="What really happened">no real run at another gain exists</td>
<td data-label="Selector's choice">{chip("good", "stay was right")}STAY</td>
<td data-label="Binding gate">damping band</td>
<td data-label="Held-out score">its would-be pick 1062 / 17.8 (×{c2_dec["nov30_cost_ratio"]:.3f} on Nov 30) scores ×{c2_dec["dec02_cost_ratio"]:.3f} on the unseen Dec 2 logs: worse</td></tr>
<tr><td data-label="Case">CAN 11 Dec 2, latest (35 runs; the skill's own deployed stage)</td>
<td data-label="What really happened">no change was made</td>
<td data-label="Selector's choice">{chip("info", "stay, no evidence")}STAY, predicted ×{post["deployed"]["proposal"]["predicted_ratio"]:.1f}</td>
<td data-label="Binding gate">the board integrates: the PD twin cannot reproduce its logs</td>
<td data-label="Held-out score">none: a stay here is not a verdict on the gains</td></tr>
</tbody></table></div>
{figure(REAL / "heldout_wrist_r1_to_r2.png", "Wrist r1 → r2: tracking at r2 predicted from data before 09:09:20Z, each predictor against the real r2 under its own scorer (band ±20 %). Right: J over all four joints.", "Wrist r1 to r2 prediction errors per predictor", 1300)}
<details><summary>C2: the candidates nominated on Nov 30, scored on the unseen Dec 2 logs (twin-only)</summary>
{figure(REAL / "heldout_can11_nominate_twin_only.png", f"Each candidate's twin cost on the Nov 30 logs (x) and on the unseen Dec 2 logs (y); dashed = the 10 % bar. Rank agreement Spearman {c2['scored_on_2026_12_02']['spearman']:.2f}.", "Nominated vs held-out twin cost per candidate", 720)}
</details>
</section>

<h3>6c. Still missing before claiming "deployment data improved the PID"</h3>
<ul>{"".join(f"<li>{esc(item)}</li>" for item in heldout["summary"]["missing_for_a_real_pd_only_improvement_claim"])}</ul>

<h2 id="ideal">"What is the ideal PID?"</h2>
<ul>
<li><b>As implemented</b> (pidtuna's Objective, your Nov 18–19 design): the lowest stop p90 + tracking RMS on held-out motions, at a
damping stated ahead (ζ 0.8, band 0.65–1.0), gain margin 2 (kp at most half of where a hold rings), no ringing, chatter or saturation,
and a new pick must win by 10 % or the softer as-found stays.</li>
<li><b>What the data says:</b> CAN 11's best real gains (800 / 12, the G3 ladder winner) sit at ζ
{reallogs["case_1b_deployed_search"]["deployed_si"]["zeta"]:.2f} by the given model, outside the band, and depend on the hold integral;
the band and the PD-only rule would refuse them. So the "ideal" is open: D1 and D4 below.</li>
</ul>

<h2 id="needs-you">Needs you</h2>
<div class="decide">
<div class="card"><h3>D1. Integrating boards (contract §12)</h3>
<p><b>Default in force:</b> strict PD; score PD against the integrating as-found; keep the as-found unless PD wins by 10 % (never writes a
worse controller).</p>
<p><b>Evidence:</b> on CAN 11's twin PD loses ×{best_con:.2f} to ×{best_dep:.1f} (stop error); tuned kp / kd with the integral left on:
×{seed7["iii_contract"]["cost_vs_i"]:.2f} on pidtuna's tapes but ×{suite["iii_contract"]["cost_vs_first"]:.2f} on the deployment's own suite.</p>
<p class="rec">{chip("good", "recommend")}Keep the default. Add an opt-in, per-deployment "keep the integral, tune kp / kd around it" mode
only if you want the pendulum tuned.</p></div>
<div class="card"><h3>D2. Selector conservatism</h3>
<p>The 10 % bar and the 30 % fidelity gate made it miss both real wins.</p>
<p class="rec">{chip("good", "recommend")}Keep both for the automatic deployed stage (a robot in service should not wander); let the bench
stage do the exploring.</p></div>
<div class="card"><h3>D3. First real run (hardware: your word needed)</h3>
<p>TuneGains bench on CAN 11, executed by Sim to Real via rackq, ~25 min of rack time. Expected: it keeps 800 / 12 + integral and writes
nothing, proving drop-and-run end to end on hardware without changing the board.</p>
<p class="rec">{chip("info", "waiting on you")}Not started: tuning on real actuators needs your word.</p></div>
<div class="card"><h3>D4. Should a keep also have to pass the damping band?</h3>
<p>Today: no, it is reported (the note).</p>
<p class="rec">{chip("good", "recommend")}No, while D1 stands.</p></div>
</div>

<h2 id="decided">Decided for you (each with its undo)</h2>
<ul>
<li>Fixed a ruler bug in A2 (NaN fields in pidtuna's PlantModel never compare equal on Python 3.13+), not a gate change. Undo:
<code>git revert {git("rev-parse", "--short", "1f4c2c4") or "1f4c2c4"}</code></li>
<li>Contract v1.1 for real boards, plus its clarifications. Undo: <code>git revert 8974b05 f3ca86e</code></li>
<li>Strict-PD default with keep-if-PD-loses (D1). Undo: revert {sha("33ac846")} to go back to v1 (not recommended: v1 wrote a ×5 worse
PD).</li>
<li>Report-only notes: the as-found's own gates on every run ({sha("754b16d")}); pidtuna's notes labelled as its REJECTED PD candidate on a
keep ({sha(notes_fix) if notes_fix else "<i>not committed yet</i>"}). Undo: revert either.</li>
<li>Landed robot_skills main on origin (merge of origin/main {sha(merge) if merge else ""}, then push); origin/main @ {sha(origin)}.</li>
</ul>

<h2 id="not-done">Deliberately not done</h2>
<ul>
<li>No hardware.</li>
<li>No pidtuna change. Noted for pidtuna: its bandwidth sweep's downward step skips the kd cap; worth a fix there.</li>
<li>bam_ws's older <code>bam_pid_tunning</code> copy left alone: it still tunes FF too; superseded.</li>
<li>No cloud lane: the inputs live on <code>/archive</code>; the memory crisis was handled with one shared lock, 2 workers and 4–5 GB
caps.</li>
</ul>

<h2 id="where">Where it lives</h2>
<ul>
<li>robot_skills: <code>src/robot_skills/skills/tune_gains/</code>, <code>skills/trees/TuneGains*.xml</code>,
<code>tasks/trees/EnsureGainsTuned.xml</code>, <code>docs/TUNE_GAINS_CONTRACT.md</code>,
<code>tests/acceptance/test_tune_gains_{{skill,arm,real_boards}}.py</code>, <code>examples/tune_gains_can11.py</code>,
<code>docs/tune_gains/{{real_logs_check.py, heldout_checks.py, repro_tracking_abort.py, *.json}}</code>.</li>
<li>This page: <code>docs/tune_gains/build_report.py</code> (numbers from the committed JSONs, shas from git at build time).</li>
</ul>
<p>Run the sim proof:</p>
<pre><code>cd /home/bam/bam_ws/src/core/robot_skills &amp;&amp; uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid pytest tests/acceptance -q</code></pre>
</main><script>{JS}</script></body></html>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    size = OUT.stat().st_size
    print(f"{OUT}  {size / 1e6:.2f} MB" + ("" if size <= PAGE_BUDGET else f"  OVER the {PAGE_BUDGET / 1e6:.1f} MB preview budget"))
    return OUT


# ------------------------------------------------------------------------------------------------------------------ hero
def record_hero() -> None:
    """Record robot_bt's real viewer replaying the recorded trace, one screenshot per trace event, into WebM + MP4 + a small GIF."""
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        frames_dir = Path(tmp)
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900})
            # The viewer remembers its panel widths (its own splitters); narrower side panels leave the tree the room.
            page.add_init_script("localStorage.setItem('robot_bt:size:left','300');localStorage.setItem('robot_bt:size:right','420');"
                                 "localStorage.setItem('robot_bt:size:browser','150');")
            page.goto(VIEWER.as_uri())
            page.wait_for_function("window.robotBt && window.robotBt.frames.length > 0")
            count = page.evaluate("window.robotBt.frames.length")
            shots = []
            for index in range(-1, count):
                page.evaluate(f"window.robotBt.go({index})")
                page.wait_for_timeout(450)  # the viewer's camera glide is 260 ms
                path = frames_dir / f"f{index + 1:03d}.png"
                page.screenshot(path=str(path))
                shots.append(path)
        finally:
            browser.close()
        # Hold the opening (whole tree), each event 0.42 s, the long TuneOnTrajectories tick a little longer, the end 3 s.
        durations = [1.4] + [0.42] * (len(shots) - 2) + [3.0]
        concat = frames_dir / "list.txt"
        concat.write_text("".join(f"file '{p}'\nduration {d}\n" for p, d in zip(shots, durations)) + f"file '{shots[-1]}'\n")
        base = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat)]
        scale = "scale=1280:-2:flags=lanczos,fps=10"
        subprocess.run(base + ["-vf", scale + ",format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-tune",
                               "stillimage", "-movflags", "+faststart", "-an", str(HERO["mp4"])], check=True)
        # WHY these settings: a held UI frame costs VP9 almost nothing between keyframes; crf 50 keeps the text legible at
        # ~1/3 of crf 42's size, so the page stays under the preview's 1.9 MB.
        subprocess.run(base + ["-vf", "scale=1280:-2:flags=lanczos,fps=5", "-c:v", "libvpx-vp9", "-crf", "50", "-b:v", "0",
                               "-g", "600", "-row-mt", "1", "-deadline", "good", "-cpu-used", "2", "-an", str(HERO["webm"])],
                       check=True)
        subprocess.run(base + ["-vf", "fps=4,scale=720:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=40:stats_mode=diff[p];"
                                      "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(HERO["gif"])], check=True)
    for path in HERO.values():
        print(f"{path}  {path.stat().st_size / 1e3:.0f} kB")


# ------------------------------------------------------------------------------------------------------------------ shots
def render_shots() -> None:
    """Render the finished page headlessly (desktop light + dark, phone), check for horizontal scroll, save screenshots."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            for name, opts in (("desktop", {"viewport": {"width": 1280, "height": 900}, "color_scheme": "light"}),
                               ("desktop-dark", {"viewport": {"width": 1280, "height": 900}, "color_scheme": "dark"}),
                               ("phone", {"viewport": {"width": 390, "height": 844}, "device_scale_factor": 2, "is_mobile": True,
                                          "has_touch": True, "color_scheme": "light"})):
                page = browser.new_context(**opts).new_page()
                page.goto(OUT.as_uri())
                page.wait_for_timeout(1500)
                over = page.evaluate("document.documentElement.scrollWidth - innerWidth")
                hero = page.evaluate("(() => { const h = document.getElementById('hero'); return h ? h.tagName : 'none'; })()")
                print(f"{name}: horizontal overflow {over}px, hero shown as <{hero.lower()}>")
                page.screenshot(path=SHOT.format(name))
                for anchor in ("drop", "sim", "ff", "can11", "real", "needs-you"):
                    page.evaluate(f"document.getElementById('{anchor}').scrollIntoView()")
                    page.wait_for_timeout(300)
                    page.screenshot(path=SHOT.format(f"{name}-{anchor}"))
                if name == "desktop":  # the GIF fallback path: swap it in and check the image decodes
                    page.evaluate("document.getElementById('hero-sec').scrollIntoView(); window.heroGif()")
                    page.wait_for_timeout(800)
                    width = page.evaluate("document.getElementById('hero').naturalWidth || 0")
                    print(f"desktop: GIF fallback decodes at {width}px wide")
                    page.screenshot(path=SHOT.format("desktop-gif-fallback"))
                page.context.close()
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hero", action="store_true", help="re-record the hero video from robot_bt's viewer (needs playwright)")
    parser.add_argument("--shots", action="store_true", help="render the page headlessly and save screenshots (needs playwright)")
    parser.add_argument("--tests", type=Path, nargs="*", help="test logs to read the pass counts from (newest first)")
    args = parser.parse_args()
    if args.hero:
        record_hero()
    build(args.tests)
    if args.shots:
        render_shots()
