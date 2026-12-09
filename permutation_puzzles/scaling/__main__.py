"""Train until validation flattens; all scientific controls are in config.py."""

import argparse, fcntl
from .config import ARMS, SEEDS, DATA, run_name
from .data import prepare, load_pool
from .training import train
from permutation_puzzles.experiment import configure
from permutation_puzzles.checkpoint import StopRequest, InterruptedRun


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, default=0)
    a = p.parse_args()
    configure("cuda")
    stop = StopRequest()
    stop.install()
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()
    with (DATA / (run_name(a.model, a.seed) + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a.model, a.seed, load_pool(), stop)


if __name__ == "__main__":
    try:
        main()
    except InterruptedRun as e:
        print(e)
        raise SystemExit(75)
