"""Evaluate the parameter-free Fourier matched filter on fixed starts."""

import argparse, json, time
from pathlib import Path
import torch
from .data import cohort
from .io import ROOT, save_json, digest, sources
from .heuristic_features import PreparedFourierFeatures
from .fourier_heuristic import FourierFilter
from .value_iteration import pad_sets
from .search import beam_search
from .checkpoint import StopRequest, InterruptedRun
from .experiment import configure


def evaluate(name, width, output, device):
    configure(device)
    cases = cohort(name)
    assert len(cases["starts"][0]) == 16
    stop = StopRequest()
    stop.install()
    output = Path(output)
    ident = dict(
        cohort_sha256=digest(ROOT / f"datasets/{name}.json.gz"),
        width=width,
        depth=96,
        inverses=False,
        sources=sources(),
        torch=torch.__version__,
    )
    record = (
        json.loads(output.read_text())
        if output.exists()
        else dict(identity=ident, lengths=[], nodes=[], complete=False)
    )
    assert record["identity"] == ident
    per = cases["per_set"]
    assert len(record["lengths"]) % per == 0
    for i in range(len(record["lengths"]) // per, len(cases["sets"])):
        stop.check()
        moves = cases["sets"][i]
        model = FourierFilter(PreparedFourierFeatures([moves])).to(device).eval()
        p, m = pad_sets([moves] * per, 16, device)
        s = torch.tensor(cases["starts"][i * per : (i + 1) * per], device=device)
        lengths, nodes = beam_search(
            model, s, p, m, width, 96, chunk=512, check_stop=stop.check
        )
        record["lengths"] += lengths.tolist()
        record["nodes"] += nodes.tolist()
        save_json(output, record)
        print(f"{i + 1}/{len(cases['sets'])} sets", flush=True)
    record.update(
        complete=True,
        count=len(record["lengths"]),
        solved=sum(x >= 0 for x in record["lengths"]),
    )
    save_json(output, record)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--cohort", choices=["development", "fresh"], default="development")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    evaluate(a.cohort, a.width, a.output, a.device)


if __name__ == "__main__":
    try:
        main()
    except InterruptedRun as e:
        print(e)
        raise SystemExit(75)
