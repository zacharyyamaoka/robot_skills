"""ChArUco conveyor sweep: a pure static plan of belt jogs, detector waits and capture bursts, played by run_hw_sequence.

WHY a static description and no coordinating loop (Zach, 2026-12-01): "Driving the conveyor belt forward and backwards is
100% a hwCommand with conveyor commands mixed in with image capture commands ... keep the skill simpler: it outputs the
static description and our more general hwCommandController executes it." So this module only builds a
`HwCommandSequence` (robot_msgs 0.14, PEP 0002) and reads the `Recording` it produced; the belt, the cameras and the
detectors are bound by whoever runs it.

The plan, for cameras ``("cam_a", "cam_b")`` in the belt's forward order, the board placed upstream of cam_a:

    belt run +v -> wait cam_a_board sees the board centred -> stop -> burst on cam_a -> emit "captured"
    belt run +v -> wait cam_b_board sees it centred        -> stop -> burst on cam_b -> emit
    belt run -v -> wait cam_a_board ...                    -> stop -> burst on cam_a -> emit     (then +v again per pass)

Each wait also fails once the belt has moved `max_leg_travel_m` (a lost board never runs the belt off its end) or after
`leg_timeout_s`; a failed wait aborts the run and the runner stops the belt.

Reference behaviour (the first conveyor calibration, bam_brain af5b42d 2024-12-06 and bam_calibration's
conveyor_calibration.py, Dec 2024): a ChArUco board, belt at a fixed speed until `detectBoard` sees > 90 % of the inner
corners, 10-20 s per leg, then stop / reverse and read the belt encoder at the stop. "Seen" here is the same corner
fraction; "centred" (offset from the camera's axis along the belt) is the addition that makes the stop point repeatable.

Detector contract (bound as each `<camera>_board` sensor, e.g. robot_msgs.control.Detector over the camera and a
ChArUco detect function): signals ``corner_fraction`` (detected inner corners / all, 0..1) and ``centre_offset_m``
(|board centre - camera axis| along the belt, m; NaN when not seen). The belt publishes ``position_m``.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_msgs.control import HwCommandSequence, Recording

# The reference run's corner threshold (af5b42d: "percent_detected > 90").
SEEN_FRACTION = 0.9


def _visits(cameras: tuple[str, ...], passes: int) -> list[tuple[str, int]]:
    """(camera, direction) in order: forward over every camera, back over all but the one the board is under, ..."""
    visits = [(camera, +1) for camera in cameras]
    for leg in range(1, 2 * passes):
        direction = -1 if leg % 2 else +1
        order = cameras[::-1] if direction < 0 else cameras
        visits.extend((camera, direction) for camera in order[1:])
    return visits


def charuco_conveyor_sweep_sequence(
    cameras: Sequence[str],
    *,
    belt: str = "belt",
    jog_speed_m_s: float = 0.04,
    burst: int = 3,
    passes: int = 1,
    seen_fraction: float = SEEN_FRACTION,
    centred_tol_m: float = 0.005,
    leg_timeout_s: float = 30.0,
    max_leg_travel_m: float = 1.0,
    poll_s: float = 0.02,
) -> HwCommandSequence:
    """Plan the sweep over `cameras` (listed in the belt's forward order). Capture tags are
    ``"<camera>/<visit>/<k>"``; each visit's wait fires as the trigger ``"<camera>@<visit>"``."""
    from robot_msgs.control import (
        Capture, ConveyorCommand, Emit, HwCommandSequence, HwStep, SignalCondition, SignalDelta, WaitFor,
    )

    cameras = tuple(cameras)
    if not cameras or len(set(cameras)) != len(cameras) or any(not isinstance(c, str) or not c for c in cameras):
        raise ValueError("the sweep needs one or more distinct camera addresses")
    if burst < 1 or passes < 1:
        raise ValueError("burst and passes must be >= 1")
    if not jog_speed_m_s > 0:
        raise ValueError("jog_speed_m_s must be positive")
    devices = {belt: "conveyor", "sweep": "trigger"}
    for camera in cameras:
        devices[camera] = "camera"
        devices[f"{camera}_board"] = "sensor"
    steps = []
    for visit, (camera, direction) in enumerate(_visits(cameras, passes)):
        board = f"{camera}_board"
        steps += [
            HwStep(belt, ConveyorCommand.run(direction * jog_speed_m_s)),
            HwStep(board, WaitFor(
                (SignalCondition(f"{board}/corner_fraction", ">=", seen_fraction),
                 SignalCondition(f"{board}/centre_offset_m", "<=", centred_tol_m)),
                timeout_s=leg_timeout_s,
                name=f"{camera}@{visit}",
                fail_when=(SignalDelta(f"{belt}/position_m", max_leg_travel_m),),
                poll_s=poll_s,
            )),
            HwStep(belt, ConveyorCommand.stop()),
            *(HwStep(camera, Capture(f"{camera}/{visit}/{k}")) for k in range(burst)),
            HwStep("sweep", Emit("captured", {"camera": camera, "visit": visit, "direction": direction})),
        ]
    return HwCommandSequence(devices, tuple(steps), f"ChArUco conveyor sweep over {', '.join(cameras)}")


def belt_positions(recording: Recording, belt: str = "belt") -> dict[str, list[float]]:
    """Belt position (m) at every capture, per camera: where the board sat centred under each camera."""
    out: dict[str, list[float]] = {}
    for tag, record in recording.captures.items():
        camera = tag.split("/", 1)[0]
        out.setdefault(camera, []).append(float(record.signals[f"{belt}/position_m"]))
    return out


def camera_spacing_m(recording: Recording, cameras: Sequence[str], belt: str = "belt") -> dict[tuple[str, str], float]:
    """Belt travel between neighbouring cameras' centred stops (mean over visits, both directions): the cameras'
    spacing along the belt in belt-encoder metres."""
    positions = belt_positions(recording, belt)
    cameras = tuple(cameras)
    means = {camera: sum(positions[camera]) / len(positions[camera]) for camera in cameras}
    return {(a, b): means[b] - means[a] for a, b in pairwise(cameras)}


__all__ = ["SEEN_FRACTION", "belt_positions", "camera_spacing_m", "charuco_conveyor_sweep_sequence"]
