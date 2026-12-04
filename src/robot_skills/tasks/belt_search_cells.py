"""The cells the SearchBelt tree runs on: a simulated belt with items on it, and the rig's belt-net + stock look.

    cell = sim_belt_cell(items_mm=(250,))          # an item 250 mm upstream: the belt runs +250 to centre it
    cell = net_belt_cell()                         # the rig: belt-net (lease, goto, status) + $BELT_LOOK_CMD

A cell is what `robot_skills.tasks.search_belt.search_belt(cell)` hands the tree as `robot=`: the parts `belt`, `look`
and `events`, `clock_s()` and `wait_s(dt)` (robot_bt ticks a robot every 10 ms and lets the robot's own clock pass), and
optionally `open()` / `close()` around a search.

Sim and real are one switch here (Zach: sim -> real is one switch). The sim belt moves at the commanded speed, refuses
a speed over the netbelt fake's 50 mm/s cap, and records every position it passed, so a test can prove the belt never
went past the search's cap. The sim look takes its frame when it is asked and answers `look_s` later, like a camera.

The rig cell, said plainly: NOT run on the real belt from here (device-free lane). Its belt is belt-net's CLI
(`/home/bam/hyper_rgb/netbelt/.venv/bin/belt-net`, `$BELT_NET`): `acquire --ttl` at open, `goto <start+offset>` per leg
(position-controlled, so the cap holds exactly; it moves at belt_node's own move speed, so `speed_mm_s` is not used on
the rig), `status --json` for the position, `hold-still` + `release` at close; a halt sends SIGTERM, on which belt-net
stops the belt. Its look is `$BELT_LOOK_CMD`, one shell command that prints the stock look's JSON (bam_rack_twin
`hardware.belt_look --json`); found = a target with `graspable` true and no `refusals`, the launcher's own rule
(lift_drop_session.sh). Exit codes: belt-net 2 is a definite refusal (the belt never moved); anything else non-zero
leaves the position uncertain, and the search ends either way.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from robot_skills.skills.belt_search import ItemsInView

BELT_NET = "/home/bam/hyper_rgb/netbelt/.venv/bin/belt-net"
SIM_SPEED_CAP_MM_S = 50.0  # netbelt fake_belt.py: the real belt's uncalibrated cap; over it is refused, not clamped


@dataclass(frozen=True)
class Answer:
    """A finished call, as robot_bt's `Outcome` reads (value, error, started_s, finished_s); no robot_bt import."""

    value: Any
    error: str = ""
    started_s: float = 0.0
    finished_s: float = 0.0


class Records:
    """The `events` part for a search outside the pick loop: keeps what the leaves emit."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def emit(self, event) -> None:
        self.events.append(event)


# ---- the simulated cell ---------------------------------------------------------------------------------------------
class SimBelt:
    """A belt that moves at the commanded speed. `trail` is every position it passed (one per clock step)."""

    def __init__(self, position_mm: float = 0.0, speed_cap_mm_s: float = SIM_SPEED_CAP_MM_S,
                 refuse_after_moves: int | None = None) -> None:
        self.position = float(position_mm)
        self.speed_cap_mm_s = float(speed_cap_mm_s)
        self.refuse_after_moves = refuse_after_moves
        self.target: float | None = None
        self.speed = 0.0
        self.state = "done"
        self.moves: list[tuple[float, float]] = []  # (delta_mm, speed_mm_s) per command
        self.stops = 0
        self.trail: list[float] = [self.position]

    def position_mm(self) -> float:
        return self.position

    def start(self, delta_mm: float, speed_mm_s: float) -> None:
        if self.refuse_after_moves is not None and len(self.moves) >= self.refuse_after_moves:
            self.state = "refused: lease lost (sim)"
            return
        if not 0.0 < speed_mm_s <= self.speed_cap_mm_s:
            self.state = f"refused: {speed_mm_s:g} mm/s over cap {self.speed_cap_mm_s:g} mm/s"
            return
        self.moves.append((float(delta_mm), float(speed_mm_s)))
        self.target, self.speed, self.state = self.position + float(delta_mm), float(speed_mm_s), "moving"

    def status(self) -> str:
        return self.state

    def stop(self) -> None:
        self.stops += 1
        self.target, self.state = None, "done"

    def advance(self, dt: float) -> None:
        if self.state != "moving" or self.target is None:
            return
        step = self.speed * dt
        gap = self.target - self.position
        if abs(gap) <= step:
            self.position, self.target, self.state = self.target, None, "done"
        else:
            self.position += step if gap > 0 else -step
        self.trail.append(self.position)

    @property
    def travelled_mm(self) -> float:
        return sum(abs(b - a) for a, b in zip(self.trail, self.trail[1:]))


class _SimPending:
    def __init__(self, ready_s: float, answer: Answer, clock: Callable[[], float]) -> None:
        self.ready_s, self.answer, self.clock, self.cancelled = ready_s, answer, clock, False

    def poll(self):
        if self.cancelled:
            return Answer(None, error="cancelled", started_s=self.answer.started_s, finished_s=self.clock())
        return self.answer if self.clock() + 1e-9 >= self.ready_s else None

    def cancel(self) -> None:
        self.cancelled = True


class SimLook:
    """The look: the frame is taken when asked, the answer comes `look_s` later. An item is in view when the belt has
    run within `view_half_mm` of its offset (`items_mm`: how far the belt must run to centre it)."""

    def __init__(self, cell: SimBeltCell, items_mm: Sequence[float], view_half_mm: float, look_s: float) -> None:
        self.cell, self.items_mm, self.view_half_mm, self.look_s = cell, tuple(items_mm), view_half_mm, look_s
        self.frames: list[tuple[float, float]] = []  # (time, belt position) of every frame taken
        self.where = "sim"

    def seen_at(self, belt_mm: float) -> ItemsInView:
        items = tuple({"item": f"item{i}", "offset_mm": item, "from_centre_mm": belt_mm - item}
                      for i, item in enumerate(self.items_mm) if abs(belt_mm - item) <= self.view_half_mm)
        return ItemsInView(found=bool(items), items=items, stamp=self.cell.now, belt_mm=belt_mm,
                           detail=f"{len(items)} in view at belt {belt_mm:+.1f} mm")

    def submit(self, **inputs):
        now, belt_mm = self.cell.now, self.cell.belt.position
        self.frames.append((now, belt_mm))
        return _SimPending(now + self.look_s, Answer(self.seen_at(belt_mm), started_s=now, finished_s=now + self.look_s),
                           lambda: self.cell.now)


class SimBeltCell:
    """Belt + look + events on one simulated clock; robot_bt's run loop calls `wait_s` between ticks."""

    def __init__(self, items_mm: Sequence[float] = (), *, view_half_mm: float = 60.0, look_s: float = 0.5,
                 start_mm: float = 0.0, refuse_after_moves: int | None = None) -> None:
        self.now = 0.0
        self.belt = SimBelt(start_mm, refuse_after_moves=refuse_after_moves)
        self.look = SimLook(self, [start_mm + item for item in items_mm], view_half_mm, look_s)
        self.events = Records()

    def clock_s(self) -> float:
        return self.now

    def wait_s(self, dt: float) -> None:
        self.now += dt
        self.belt.advance(dt)


def sim_belt_cell() -> SimBeltCell:
    """CLI factory: `$SIM_ITEMS_MM` (comma list, e.g. "250" or "-150,400"; empty: nothing on the belt)."""
    raw = os.environ.get("SIM_ITEMS_MM", "250")
    return SimBeltCell(tuple(float(v) for v in raw.split(",") if v.strip()))


# ---- the rig cell (belt-net + the stock look) -----------------------------------------------------------------------
def _run(argv: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout_s, check=False)


class NetBelt:
    """belt-net as a `Belt`: goto per leg in a child process (never blocking the tick), status for the position."""

    def __init__(self, belt_net: str = BELT_NET, holder: str = "belt-search", ttl_s: float = 900.0,
                 reason: str = "SearchBelt: nothing in view, zigzag search") -> None:
        self.belt_net, self.holder, self.ttl_s, self.reason = belt_net, holder, ttl_s, reason
        self.proc: subprocess.Popen | None = None
        self.out: Any = None
        self.last_status = "done"

    def _cmd(self, *args: str) -> list[str]:
        return [self.belt_net, *args, "--holder", self.holder]

    def open(self) -> None:
        done = _run(self._cmd("acquire", "--ttl", f"{self.ttl_s:g}", "--reason", self.reason), 30.0)
        if done.returncode != 0:
            raise RuntimeError(f"belt lease refused (rc {done.returncode}): {(done.stdout + done.stderr).strip()[-200:]}")

    def close(self) -> None:
        self.stop()
        _run(self._cmd("hold-still"), 20.0)
        _run(self._cmd("release"), 20.0)

    def position_mm(self) -> float:
        done = _run([self.belt_net, "status", "--json"], 20.0)
        if done.returncode != 0:
            raise RuntimeError(f"belt status failed (rc {done.returncode}): {(done.stdout + done.stderr).strip()[-200:]}")
        doc = json.loads(done.stdout.strip().splitlines()[-1])
        return float(doc["position_mm"])

    def start(self, delta_mm: float, speed_mm_s: float) -> None:
        target = self.position_mm() + float(delta_mm)
        # WHY goto, not move or speed: absolute and position-controlled, so a leg ends on its turnaround and the cap
        # holds; one command per leg (steps <= 5 mm move about half, memory belt-sign-and-items-in-view)
        timeout = abs(float(delta_mm)) / 10.0 + 30.0
        self.out = tempfile.TemporaryFile(mode="w+")  # noqa: SIM115 - held open for the child; closed when dropped after it answers
        self.proc = subprocess.Popen(self._cmd("goto", f"{target:.1f}", "--timeout", f"{timeout:.0f}"),
                                     stdout=self.out, stderr=subprocess.STDOUT, text=True)

    def status(self) -> str:
        if self.proc is None:
            return self.last_status
        rc = self.proc.poll()
        if rc is None:
            return "moving"
        self.out.seek(0)
        tail = self.out.read().strip()[-200:]
        self.proc, self.out = None, None
        self.last_status = ("done" if rc == 0 else f"refused: belt-net rc 2: {tail}" if rc == 2
                            else f"uncertain: belt-net rc {rc}: {tail}")
        return self.last_status

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)  # belt-net stops the belt on SIGTERM
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc, self.out, self.last_status = None, None, "done"


class _CommandPending:
    def __init__(self, command: str, clock: Callable[[], float], parse: Callable[[str, float], ItemsInView]) -> None:
        self.clock, self.parse, self.started_s = clock, parse, clock()
        self.out = tempfile.TemporaryFile(mode="w+")  # noqa: SIM115 - held open for the child; closed when dropped after it answers
        self.proc = subprocess.Popen(command, shell=True, stdout=self.out, stderr=subprocess.DEVNULL, text=True,
                                     start_new_session=True)

    def poll(self):
        rc = self.proc.poll()
        if rc is None:
            return None
        self.out.seek(0)
        text = self.out.read()
        now = self.clock()
        if rc != 0:
            return Answer(None, error=f"look rc {rc}", started_s=self.started_s, finished_s=now)
        try:
            return Answer(self.parse(text, self.started_s), started_s=self.started_s, finished_s=now)
        except (ValueError, KeyError, TypeError) as error:
            return Answer(None, error=f"look output: {error}", started_s=self.started_s, finished_s=now)

    def cancel(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)


def look_json_items(text: str, stamp: float = 0.0) -> ItemsInView:
    """The stock look's JSON (bam_rack_twin belt_look --json) as ItemsInView: found = a target with `graspable` true
    and no `refusals` (lift_drop_session.sh's rule)."""
    doc = json.loads(text[text.index("{"):])
    targets = tuple(doc.get("targets") or ())
    good = tuple(t for t in targets if t.get("graspable") is True and not t.get("refusals"))
    return ItemsInView(found=bool(good), items=good, stamp=stamp,
                       detail=f"{len(good)} graspable of {len(targets)} targets", raw=doc)


class CommandLook:
    """A shell command that prints the look's JSON, as a `Look`."""

    def __init__(self, command: str, clock: Callable[[], float] = time.monotonic) -> None:
        self.command, self.clock, self.where = command, clock, "subprocess"

    def submit(self, **inputs):
        return _CommandPending(self.command, self.clock, look_json_items)


@dataclass
class NetBeltCell:
    belt: NetBelt
    look: CommandLook
    events: Records = field(default_factory=Records)

    def clock_s(self) -> float:
        return time.monotonic()

    def wait_s(self, dt: float) -> None:
        time.sleep(dt)

    def open(self) -> None:
        self.belt.open()

    def close(self) -> None:
        self.belt.close()


def net_belt_cell() -> NetBeltCell:
    """CLI factory for the rig: `$BELT_LOOK_CMD` (required: prints the look's JSON), `$BELT_NET`, `$BELT_HOLDER`."""
    command = os.environ.get("BELT_LOOK_CMD", "").strip()
    if not command:
        raise SystemExit("set BELT_LOOK_CMD to a command that prints the stock look's JSON (belt_look --json)")
    belt = NetBelt(os.environ.get("BELT_NET", BELT_NET), os.environ.get("BELT_HOLDER", "belt-search"))
    return NetBeltCell(belt=belt, look=CommandLook(command))


__all__ = ["Answer", "CommandLook", "NetBelt", "NetBeltCell", "Records", "SimBelt", "SimBeltCell", "SimLook",
           "look_json_items", "net_belt_cell", "sim_belt_cell"]
