"""Tasks: a job with a done-condition, composed from skills (reports/skills-tasks-missions-layout-2026-11-30.html).

- `preflight`: `with preflight(ARM, name, uses=..., scene_id=...)` ticks trees/PreflightCheck.xml, runs your block,
  saves stamped state (robot_bt.session does the ticking).
- `bringup`: `run_bringup(...)` (trees/BringupForTesting.xml, BringupAndVerifyScene.xml).
- `acceptance`: Deployment Acceptance Tests, one generated tree per model type (acceptance/trees/).
- `leaves/`: the state checks and flags a task asks (IsHomed, IsFaulted, ClearHomed, SetWarmedUp, Uses, ...).
- `trees/`: PreflightCheck, Bringup, BringupForTesting, BringupAndVerifyScene, WarmUp, WarmUpCoverage,
  HandlePowerCycle, EnsureCalibrated, EnsureHomed, EnsureWarmedUp. `scenarios/`: Bringup's simulated scenarios.

A task may import skills/ and robot_bt, never missions/ (tests/test_layers.py). robot_bt is the `bt` extra.
"""
