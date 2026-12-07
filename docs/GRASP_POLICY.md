# Grasp policy: moved to robot_grasp_selector

Grasp selection is its own package since 2026-12-06: **`/home/bam/robot_grasp_selector`**.

- The policy, census and ideas (this file's old content, with provenance): `/home/bam/robot_grasp_selector/docs/GRASP_POLICY.md`
- The API (`select` -> one pick + every row's gates and scores; policies `default`, `legacy`, ...): `docs/API.md` there
- What moved, the pick_loop_agent `--selector legacy|select` flag and the landing steps: `docs/MIGRATION.md` there

Here, `robot_skills.pick_loop.grasp_select` and `grasp_rank` are shims over `robot_grasp_selector.compat` (the `legacy` policy),
held bit for bit to the pre-move output by `tests/test_grasp_select.py`.
