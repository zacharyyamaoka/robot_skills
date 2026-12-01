"""python -m robot_skills.tasks.acceptance run|gates|tree|models (see __init__)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import BASE_MODEL, MODELS, default_node, gates_of, ordered, plan
from .result import latest_path
from .run import run_acceptance_test, run_ladder
from .tree import model_xml, tree_id


def _model_name(args) -> str:
    if args.model:
        return args.model
    if args.rung:
        return BASE_MODEL[args.rung]
    raise SystemExit("give --rung or --model")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robot_skills.tasks.acceptance")
    sub = parser.add_subparsers(dest="verb", required=True)
    run = sub.add_parser("run", help="run one deployment's acceptance test (mock: no robot) and save the result")
    run.add_argument("deployment")
    run.add_argument("--rung", choices=list(BASE_MODEL))
    run.add_argument("--model", choices=list(MODELS))
    run.add_argument("--inject", action="append", default=[], help="a gate id to fail (mock); repeatable")
    run.add_argument("--with-children", action="store_true", help="run every sub-assembly first, bottom-up")
    run.add_argument("--no-save", action="store_true")
    run.add_argument("--accepted-by", help="the human sign-off (a facility or a first install needs it to be green)")
    for name in ("gates", "tree"):
        p = sub.add_parser(name)
        p.add_argument("--rung", choices=list(BASE_MODEL))
        p.add_argument("--model", choices=list(MODELS))
        if name == "tree":
            p.add_argument("--out")
    sub.add_parser("models", help="every model type, its rung, base and children")
    args = parser.parse_args(argv)

    if args.verb == "run":
        runner = run_ladder if args.with_children else run_acceptance_test
        out = runner(args.deployment, inject=args.inject, save=not args.no_save, rung=args.rung,
                     model_name=args.model, accepted_by=args.accepted_by)
        for result in (out if isinstance(out, list) else [out]):
            print(f"{result.deployment:60s} {result.model:17s} {result.verdict:5s} mode={result.mode} "
                  f"{result.counts} {result.duration_s:g}/{result.budget_s:g} s"
                  + (f"  -> {latest_path(result.deployment)}" if not args.no_save else ""))
        return 0
    if args.verb == "models":
        for m in MODELS.values():
            kids = ", ".join(f"{c.label}={c.model}" for c in m.children)
            print(f"{m.name:17s} rung={m.rung:9s} base={m.base or '-':9s} gates={len(gates_of(m.name)):2d} "
                  f"children=[{kids}]  {m.description}")
        return 0
    name = _model_name(args)
    if args.verb == "tree":
        xml = model_xml(name)
        if args.out:
            Path(args.out).write_text(xml)
            print(f"{tree_id(name)} -> {args.out}")
        else:
            sys.stdout.write(xml)
        return 0
    items = ordered(plan(default_node(name, name)))
    print(f"{'stage':12s} {'gate':28s} {'run':6s} {'place':8s} {'who':5s} {'budget_s':>9s}  {'prov':9s} title / target / check")
    for p in items:
        g = p.gate
        print(f"{g.stage:12s} {p.id:28s} {p.run:6s} {g.placement:8s} {g.witness:5s} {g.budget_s:9g}  {g.provenance:9s} "
              f"{g.title} | {g.target} | {g.check or '(no check yet)'}")
    tree_budget = sum(p.gate.budget_s for p in items if p.run == "tree")
    print(f"{len(items)} gates ({sum(p.run == 'tree' for p in items)} in the tree), tree budget {tree_budget:g} s "
          f"= {tree_budget / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
