"""Reproduce the short-scramble and uniform greedy columns on development puzzles."""

import argparse, fcntl, json
from pathlib import Path
import numpy as np
from .data import cohort
from .io import ROOT, digest, sources, save_json
from .inverse_moves import inverse_closed
from .move_sets import walk_analysis
from .experiment import configure, load_model
from .value_iteration import evaluate
from .checkpoint import StopRequest, InterruptedRun


def run(config, weights, output, device):
    configure(device)
    assert config["n"] == 16
    cases = cohort("development")
    model = load_model(config, weights, device)
    stop = StopRequest()
    stop.install()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(
        config=config,
        weights_sha256=digest(weights),
        sources=sources(),
        cohort_sha256=digest(ROOT / "datasets/development.json.gz"),
    )
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = (
            json.loads(output.read_text())
            if output.exists()
            else dict(identity=identity, rows=[], complete=False)
        )
        assert r["identity"] == identity
        for start in range(len(r["rows"]), len(cases["sets"]), 10):
            stop.check()
            sets = []
            for i in range(start, min(start + 10, len(cases["sets"]))):
                raw = cases["sets"][i]
                sets.append(
                    dict(
                        id=i,
                        family="development",
                        perms=inverse_closed(raw) if config["inverses"] else raw,
                        analysis=walk_analysis(raw, seed=i),
                    )
                )
            r["rows"] += evaluate(
                model,
                sets,
                device,
                chunk=2048,
                value_chunk=config["value_chunk"],
                check_stop=stop.check,
            )
            save_json(output, r)
            print(f"{len(r['rows'])}/100 sets evaluated", flush=True)
        r.update(
            complete=True,
            short_solve_rate=float(np.mean([x["solve_rate"] for x in r["rows"]])),
            uniform_solve_rate=float(
                np.mean([x["uniform_solve_rate"] for x in r["rows"]])
            ),
        )
        save_json(output, r)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = p.parse_args()
    run(json.loads(a.config.read_text()), a.weights, a.output, a.device)


if __name__ == "__main__":
    try:
        main()
    except InterruptedRun as e:
        print(e)
        raise SystemExit(75)
