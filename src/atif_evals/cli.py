"""The atif-evals command line."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import atif

COMMANDS = {}


def command(name):
    def wrap(fn):
        COMMANDS[name] = fn
        return fn
    return wrap


@command("validate")
def _validate(sub):
    p = sub.add_parser("validate", help="check ATIF files against v1.0 through v1.8")
    p.add_argument("dir", type=Path)

    def run(a):
        bad = 0
        for f in sorted(a.dir.glob("*.json")):
            try:
                atif.load(f)
            except atif.AtifError as e:
                print(e, file=sys.stderr)
                bad += 1
        return 1 if bad else 0
    p.set_defaults(run=run)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atif-evals")
    sub = ap.add_subparsers(required=True)
    for register in COMMANDS.values():
        register(sub)
    a = ap.parse_args(argv)
    return a.run(a)


def entry() -> None:
    sys.exit(main())
