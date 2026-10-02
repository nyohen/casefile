"""Command line: ``python -m casefile.cli {build|eval|serve}``."""
from __future__ import annotations

import argparse
import json
import sys


def build() -> None:
    from . import db, generate, risk, rules
    print("generating synthetic ledger ...", generate.generate())
    con = db.rw()
    print("alerts:", rules.generate_alerts(con))
    print("risk model:", json.dumps(risk.train(con)))
    con.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="casefile")
    p.add_argument("cmd", choices=["build", "eval", "serve"])
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    if a.cmd == "build":
        build()
    elif a.cmd == "eval":
        from . import evalharness
        res = evalharness.run_all()
        print(json.dumps(res, indent=2))
        # CI gate from the spec: fail if citation accuracy < 100% on what Casefile emits.
        bad = [r["label"] for r in res["runs"] if r["casefile"]["citation_accuracy_pct"] != 100.0]
        if bad:
            print("CI GATE FAILED: citation accuracy < 100% for", bad, file=sys.stderr)
            return 1
    else:
        import uvicorn
        uvicorn.run("casefile.api:app", host="127.0.0.1", port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
