# missions/

A **mission** is a goal for a cell, with its scope and a stop policy: "sort until the belt is empty", "maximize value
extraction this shift". It is composed from **tasks** (PreflightCheck, Bringup, CalibrateRobot,
RemoveItemsFromConveyor), which are composed from **skills** (home, recover, calibrate, pick and place).

What belongs here:

- a mission every cell of this kind could run (`SortUntilBeltEmpty` is the first candidate), as a tree in `trees/`
  plus any Python it needs, and its own leaves in `leaves/` (e.g. `IsBeltEmpty`);
- imports point down only: a mission may use tasks/ and skills/ (and robot_bt); nothing below imports a mission
  (`tests/test_layers.py`).

What does not: a mission tied to one cell (the North Shore sort) lives in that deployment's RobotMind in bam_ws, which
picks the mission to run.

Why (Zach, Nov 27 and Nov 30 2026): "Skill, Tasks, Objectives/Mission/Goal" and "A behavior tree at different levels:
Mission, Task, Skills" — reports/skills-tasks-missions-layout-2026-11-30.html, Proposal A.
