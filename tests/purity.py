"""AST checks shared by device-free skill acceptance tests."""

from __future__ import annotations

import ast

HARDWARE = {"HardwareInterface", "HardwareBackend", "BackendConfig", "HardwareDeployment"}
BACKENDS = {"sim2real", "bam_rack_twin", "bam_sim", "mujoco", "moteus", "moteus_servo", "like_keras"}


def names_in(source: str) -> tuple[list[str], list[str]]:
    """Return hardware-interface references and backend imports in one module's source."""
    hardware, backends = [], []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            hardware.extend(alias.name for alias in node.names if "hardware_interface" in alias.name)
            backends.extend(alias.name for alias in node.names if alias.name.split(".")[0] in BACKENDS)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            hardware.extend(
                f"{module}.{alias.name}"
                for alias in node.names
                if alias.name in HARDWARE or "hardware_interface" in module
            )
            if module.split(".")[0] in BACKENDS:
                backends.append(module)
        elif isinstance(node, ast.Name) and node.id in HARDWARE:
            hardware.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in HARDWARE:
            hardware.append(node.attr)
    return hardware, backends
