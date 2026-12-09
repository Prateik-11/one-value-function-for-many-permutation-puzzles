"""Public command-line interface. Scientific settings live in configs/*.json."""

import argparse, json
from pathlib import Path
from .io import ROOT, DATA


def main():
    p = argparse.ArgumentParser(
        description="One Value Function for Many Permutation Puzzles"
    )
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser(
        "prepare", help="Verify bundled inputs and certify solvability"
    )
    prep.add_argument("--n", type=int, default=16, choices=[9, 16])
    train = sub.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--config", type=Path, required=True)
    ev.add_argument("--weights", type=Path, required=True)
    ev.add_argument(
        "--cohort",
        choices=["development", "fresh", "n9_development"],
        default="development",
    )
    ev.add_argument("--width", type=int, default=512)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    exp = sub.add_parser("export-weights")
    exp.add_argument("--checkpoint", type=Path, required=True)
    exp.add_argument("--config", type=Path, required=True)
    exp.add_argument("--output", type=Path, required=True)
    diag = sub.add_parser("fine-control")
    diag.add_argument("--cohort", choices=["development", "fresh"], default="fresh")
    diag.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "prepare":
        from .data import pool, cohort

        pool(args.n)
        if args.n == 16:
            cohort("development")
            cohort("fresh")
        else:
            cohort("n9_development")
    elif args.command == "export-weights":
        import torch
        from .models import make_model
        from .checkpoint import atomic_save

        # Export only checkpoints you trust; historical resume files include Python RNG objects.
        obj = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        c = json.loads(args.config.read_text())
        if "model" in obj:
            w = obj["model"]
        elif "net" in obj:
            w = obj["net"]
        elif "state_dict" in obj:
            w = obj["state_dict"]
        else:
            w = obj
        net = make_model(c)
        net.load_state_dict(w, strict=True)
        atomic_save(dict(model=net.state_dict(), config=c), args.output)
    elif args.command == "fine-control":
        from .diagnostics import fine_control

        fine_control(args.cohort, args.output)
    else:
        from .experiment import train, evaluate
        from .checkpoint import InterruptedRun

        c = json.loads(args.config.read_text())
        try:
            if args.command == "train":
                train(c, args.output, args.device)
            else:
                evaluate(
                    c, args.weights, args.cohort, args.width, args.output, args.device
                )
        except InterruptedRun as e:
            print(e)
            raise SystemExit(75)


if __name__ == "__main__":
    from .checkpoint import InterruptedRun

    try:
        main()
    except InterruptedRun as exc:
        print(exc)
        raise SystemExit(75)
