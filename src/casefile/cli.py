"""Command line: ``python -m casefile.cli {build|eval|serve|real-run}``."""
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
    p.add_argument("cmd", choices=["build", "eval", "serve", "real-run"])
    p.add_argument("--per-group", type=int, default=2, help="real-run: alerts per (rule, benign/suspicious) group")
    p.add_argument("--out", help="real-run: also write one JSON line per case to this file")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container")
    p.add_argument("--build-if-missing", action="store_true", help="serve: build the ledger/model first if absent")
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
    elif a.cmd == "real-run":
        from . import config, realrun
        from .llm import get_provider
        provider = get_provider()  # CASEFILE_PROVIDER, e.g. openrouter; the stub works too, offline
        rows = realrun.run(provider, config.DB_PATH, realrun.pick_alerts(config.DB_PATH, a.per_group))
        if a.out:
            with open(a.out, "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        print(json.dumps(realrun.summary(rows), indent=2))
    else:
        from . import config
        if a.build_if_missing and not (config.DB_PATH.exists() and config.MODEL_PATH.exists()):
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            build()
        import uvicorn
        uvicorn.run("casefile.api:app", host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
