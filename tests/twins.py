"""Device-free twins and description priors for acceptance tests.

The rack-twin Python includes the rack model and its dependencies. Add the
sim2real environment's site-packages for full-arm contact dependencies.

An isolated run from the migration integration checkout:

    env BAM_LANE_NO_DEVICES=1 MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/bam/worktrees/capmig/integration/robot_skills/src:/home/bam/worktrees/capmig/integration/robot_msgs/src:/home/bam/worktrees/capmig/integration/robot_models/src:/home/bam/worktrees/capmig/integration/sim2real/src:/home/bam/robot_controllers/src:/home/bam/bam_ws/src/dev/bam_cad_descriptions:/home/bam/bam_ws/src/core/bam_robot_descriptions/src bwrap --ro-bind / / --dev /dev --tmpfs /run --bind /tmp /tmp -- /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -c 'import site, sys; site.addsitedir("/home/bam/sim2real/.venv/lib/python3.14/site-packages"); import pytest; sys.exit(pytest.main(sys.argv[1:]))' -q -s -p no:cacheprovider /home/bam/worktrees/capmig/integration/robot_skills/tests/test_scaffolding.py
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import replace
from os import environ
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory


def _config(name, addresses, **components):
    from robot_msgs.control import JointTable, Servo
    from robot_msgs.robot import RobotConfig

    # WHY omit transports: the test copy carries joint addresses for the adapter, independent of bus wiring.
    table = JointTable(joints={joint: Servo(can_id=address) for joint, address in addresses.items()})
    return RobotConfig.for_hardware(name, table, **components)


def _cad_copy(name):
    from bam_cad_descriptions.registry import find

    record = find("ur_wrist_test_rig_v5" if name == "ur_wrist" else "bam_fb_v2")
    record.root(fetch=False)
    return record, record.robot_description()


def _bam_named_poses():
    from robot_msgs.manipulation import named_poses_from_json

    # WHY read the pinned data: the local description checkout predates the pilot's saved READY.
    bam_ws = Path(environ.get("SIM2REAL_BAM_WS", "~/bam_ws")).expanduser()
    path = "src/dev/bam_cad_descriptions/bam_cad_descriptions/descriptions/bam_fb_v2.named_poses.json"
    exported = run(
        ["git", "-C", str(bam_ws), "show", f"c9014aeb5:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {pose.name: pose for pose in named_poses_from_json(exported)}


def copy_for(name: str):
    """Return (nominal description, transport-free RobotConfig) for one test copy.

    BAM arm configs carry the stock NamedPose records as components keyed by name.
    """
    if name in ("rack", "pendulum", "pendulum_can11"):
        from bam_rack_twin.description import station_description
        from sim2real.hardware import pendulum

        return station_description(pendulum.CAN_ID), _config(
            pendulum.NAME, {pendulum.JOINT: pendulum.CAN_ID}
        )
    if name == "ur5e":
        from bam_cad_descriptions.urdf_import import import_urdf
        from bam_robot_descriptions.benchmark.grip import r1_ur5e_urdf_path
        from robot_controllers.bench.ur5e import UR5E_JOINTS

        description = import_urdf(r1_ur5e_urdf_path(), name=name)
        return description, _config(name, dict(zip(UR5E_JOINTS, range(1, 7), strict=True)))
    if name == "ur_wrist":
        record, description = _cad_copy(name)
        joints = (joint.name for joint in description.joints.values() if joint.joint_type != "fixed")
        return description, _config(record.id, dict(zip(joints, record.roles.values(), strict=True)))
    if name in ("fivebar", "fullarm_contact", "claw"):
        from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES

        record, description = _cad_copy(name)
        addresses = {joint: record.roles[role.upper()] for joint, role in BAM_JOINT_ROLES.items()}
        claw = "revolute_5"
        if name == "fivebar":
            addresses.pop(claw)
        if name == "claw":
            joint = description.joints[claw]
            description = replace(
                description,
                name="claw",
                elements=(description.links[joint.parent], description.links[joint.child], joint),
                interests=(),
                interfaces=(),
            )
            addresses = {claw: addresses[claw]}
        poses = {} if name == "claw" else _bam_named_poses()
        return description, _config(description.name, addresses, **poses)
    raise KeyError(f"unknown test copy {name!r}")


def open_twin(name: str, world=None):
    """Open a simulated interface. `world` is supplied only to the simulator.

    The rack accepts stock TwinParameters or a servo-values mapping. A None
    world uses the rack twin of record, and the other kinds use their default
    world record. Callers own each returned interface and can use it in a with
    block.
    """
    from robot_msgs.control import HardwareInterface
    from sim2real import hardware

    if name == "camera":
        from sim2real.hardware.camera_twin import CameraTwinConfig

        return HardwareInterface.from_robot_description(
            None, CameraTwinConfig(world), config=_config("camera", {})
        )
    description, config = copy_for(name)
    if name in ("rack", "pendulum", "pendulum_can11"):
        if world is None:
            from bam_rack_twin.schedule import record_twin

            _, world = record_twin(hardware.pendulum.CAN_ID)
        # The scene is loaded into the engine during build. A private directory also avoids races between test workers.
        with TemporaryDirectory(prefix="skill-rack-twin-") as scene_dir:
            return HardwareInterface.from_robot_description(
                description, hardware.MujocoConfig(scene_dir=scene_dir), config=config, parameters=world
            )
    factories = {
        "fivebar": (hardware.FivebarTwinConfig, hardware.FivebarWorld),
        "ur5e": (hardware.Ur5eTwinConfig, hardware.Ur5eWorld),
        "fullarm_contact": (hardware.FullArmContactTwinConfig, hardware.FullArmContactWorld),
        "claw": (hardware.ClawTwinConfig, hardware.ClawWorld),
    }
    if name not in factories:
        raise KeyError(f"no simulator adapter for test copy {name!r}")
    backend, default_world = factories[name]
    return HardwareInterface.from_robot_description(
        description, backend(default_world() if world is None else world), config=config
    )


def open_devices(names: Mapping[str, str] | Iterable[str], world: Mapping[str, object] | None = None):
    """Open twins by address and return the mapping consumed by a mixed plan.

    Names may map address to twin kind or list the kinds serving as addresses.
    The optional worlds are keyed by address. Callers close the interfaces.
    """
    addressed = dict(names) if isinstance(names, Mapping) else {name: name for name in names}
    worlds = {} if world is None else world
    unknown = worlds.keys() - addressed.keys()
    if unknown:
        raise KeyError(f"worlds for undeclared devices: {sorted(unknown)!r}")
    with ExitStack() as opening:
        devices = {
            address: opening.enter_context(open_twin(kind, worlds.get(address)))
            for address, kind in addressed.items()
        }
        opening.pop_all()
    return devices
