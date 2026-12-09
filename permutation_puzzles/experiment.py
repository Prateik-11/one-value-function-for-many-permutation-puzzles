"""One-command, resumable paper training and fixed-case evaluation."""

import copy, fcntl, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from .io import ROOT, DATA, save_json, digest, sources
from . import data, value_iteration as vi
from .checkpoint import (
    atomic_save,
    load_checkpoint,
    StopRequest,
    InterruptedRun,
    TrainingCheckpoint,
)
from .inverse_moves import inverse_closed
from .models import make_model
from .settings import SETTINGS, MODEL
from . import update
from .search import beam_search
from .fourier import CACHE
from .move_sets import est_diameter, walk_analysis


def configure(device):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        CACHE.max_bytes = max(
            512 * 2**20, torch.cuda.get_device_properties(0).total_memory - 12 * 2**30
        )
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def identity(c):
    result = dict(
        config=c,
        sources=sources(),
        pool_sha256=digest(ROOT / f"datasets/n{c['n']}_moves.json.gz"),
        torch=torch.__version__,
        numpy=np.__version__,
    )
    if "continuation" in c:
        result["initial_checkpoint_sha256"] = digest(
            ROOT / c["continuation"]["checkpoint"]
        )
    return result


def make_optimizer(net, objective):
    """The paired runner supports both original and updated optimizer controls."""
    if objective["stable_targets"]:
        return torch.optim.AdamW(
            net.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"]
        )
    return torch.optim.Adam(net.parameters(), lr=SETTINGS["lr"])


def train(c, output, device="cuda", resume=True):
    if c["recipe"] not in ("original", "paired", "stable"):
        raise ValueError(f"Unknown training recipe: {c['recipe']}")
    configure(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stop = StopRequest()
    stop.install()
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ident = identity(c)
        ip = output / "identity.json"
        if ip.exists():
            assert json.loads(ip.read_text()) == ident, (
                "Configuration, environment or sources changed; use a new output directory."
            )
        else:
            save_json(ip, ident)
        if (output / "complete.json").exists():
            return
        raw = data.pool(c["n"], c["training_sets"])
        moves = [inverse_closed(p) for p in raw] if c["inverses"] else raw
        torch.manual_seed(c["seed"])
        np.random.seed(c["seed"])
        random.seed(c["seed"])
        if c["recipe"] == "original":
            original_train(c, raw, moves, output, device, stop, ident)
            return
        cfg = c["objective"]
        SETTINGS["pool_test"] = 100
        SETTINGS["value_chunk"] = c["value_chunk"]
        update.MICROBATCH = c["microbatch"]
        p, m = vi.pad_sets(moves, c["n"], device)
        if c["n"] == 9:
            count = max(map(len, moves))
            p, m = p[:, :count], m[:, :count]
        diam = torch.tensor(
            [
                est_diameter(c["n"], len(moves[i] if c["n"] == 9 else raw[i]))
                for i in range(len(raw))
            ],
            device=device,
        )
        net = make_model(c).to(device)
        target = copy.deepcopy(net).eval().requires_grad_(False)
        # Full-pool caching is optional and changes no model parameters or features.
        bank_bytes = len(p) * len(MODEL["ks"]) * (c["n"] ** 2 + c["n"] ** 4) * 8
        if (
            device == "cuda"
            and bank_bytes + 12 * 2**30
            < torch.cuda.get_device_properties(0).total_memory
        ):
            target.pool = net.attach(p, m)
        optimizer = make_optimizer(net, cfg)
        latest = output / "latest.pt"
        step = 0
        history = []
        sampler = None
        replay = None
        if cfg["replay"]:
            from .replay import Replay, replay_sample

            if device != "cuda" or "continuation" in c:
                raise ValueError(
                    "Search replay requires CUDA and a from-scratch recipe"
                )
            replay = Replay(c["n"])
            sampler = replay_sample
        if "continuation" in c:
            from .continuation import ContinuationSampler

            if c["recipe"] != "stable" or cfg["curriculum"] != "none":
                raise ValueError("Continuations use the static updated training recipe")
            spec = c["continuation"]
            sampler = ContinuationSampler(spec, raw)
            if not latest.exists():
                initial = load_checkpoint(ROOT / spec["checkpoint"])
                expected = {k: v for k, v in c.items() if k != "continuation"}
                expected["updates"] = spec["source_updates"]
                assert initial["identity"]["config"] == expected, (
                    "Continuation source config differs"
                )
                assert initial["identity"]["pool_sha256"] == ident["pool_sha256"]
                assert initial["step"] == spec["source_updates"], (
                    "Wrong continuation starting update"
                )
                net.load_state_dict(initial["model"])
                target.load_state_dict(initial["target"])
                optimizer.load_state_dict(initial["optimizer"])
                torch.set_rng_state(initial["rng"])
                np.random.set_state(initial["numpy_rng"])
                random.setstate(initial["python_rng"])
                if device == "cuda":
                    torch.cuda.set_rng_state_all(initial["cuda_rng"])
                print(
                    f"Continuing from {spec['source_updates']} updates; restarting the learning-rate schedule",
                    flush=True,
                )
        if latest.exists():
            if not resume:
                raise FileExistsError(latest)
            r = load_checkpoint(latest)
            assert r["identity"] == ident
            net.load_state_dict(r["model"])
            target.load_state_dict(r["target"])
            optimizer.load_state_dict(r["optimizer"])
            step = r["step"]
            history = r["history"]
            if replay is not None:
                replay.load(r["replay"])
            torch.set_rng_state(r["rng"])
            np.random.set_state(r["numpy_rng"])
            random.setstate(r["python_rng"])
            if device == "cuda":
                torch.cuda.set_rng_state_all(r["cuda_rng"])
            print(f"Resumed at {step}/{c['updates']}", flush=True)
        labels = None
        if cfg["loss"] == "exact" or cfg["rank"] == "oracle":
            from .exact_distances import distance_tables

            if c["n"] > 9:
                raise ValueError("Exact labels are only practical for n <= 9")
            folder = (
                DATA
                / "labels"
                / f"n{c['n']}_{ident['pool_sha256']}_{len(p)}_{c['inverses']}"
            )
            folder.mkdir(parents=True, exist_ok=True)
            from math import factorial

            labels = torch.empty(
                (len(p), factorial(c["n"])), device=device, dtype=torch.int8
            )
            with (folder / "build.lock").open("a") as label_lock:
                fcntl.flock(label_lock, fcntl.LOCK_EX)
                for first in range(0, len(p), 64):
                    stop.check()
                    path = folder / f"{first:05d}.pt"
                    last = min(first + 64, len(p))
                    if path.exists():
                        block = torch.load(path, map_location=device, weights_only=True)
                    else:
                        block = distance_tables(p[first:last], m[first:last], chunk=1)
                        assert (block >= 0).all(), (
                            "Unreachable or unsupported exact distance"
                        )
                        atomic_save(block.cpu(), path)
                    labels[first:last] = block

        def save():
            atomic_save(
                dict(
                    identity=ident,
                    step=step,
                    model=net.state_dict(),
                    target=target.state_dict(),
                    optimizer=optimizer.state_dict(),
                    history=history,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
                    numpy_rng=np.random.get_state(),
                    python_rng=random.getstate(),
                    replay=None if replay is None else replay.state(),
                ),
                latest,
            )

        t = time.monotonic()
        try:
            while step < c["updates"]:
                stop.check()
                if (
                    replay is not None
                    and step >= SETTINGS["replay_start"]
                    and step % SETTINGS["replay_every"] == 0
                    and replay.refreshed_at != step
                ):
                    replay.refresh(net, p, m, step, c["seed"], stop)
                    save()
                row = update.compute_update(
                    net,
                    target,
                    optimizer,
                    p,
                    m,
                    diam,
                    labels,
                    cfg,
                    step,
                    c["updates"],
                    c["seed"],
                    batch=c["batch"],
                    sampler=sampler,
                    replay=replay,
                )
                step += 1
                if step % c["log_every"] == 0 or step == 1:
                    row.update(step=step, seconds=time.monotonic() - t)
                    history.append(row)
                    save_json(output / "training.json", history)
                    print(json.dumps(row), flush=True)
                if step % c["checkpoint_every"] == 0:
                    save()
        except InterruptedRun:
            save()
            raise
        save()
        atomic_save(dict(model=net.state_dict(), config=c), output / "model.pt")
        save_json(output / "complete.json", dict(training_complete=True, updates=step))


def original_train(c, raw, moves, output, device, stop, ident):
    from .mixed_sampling import use_mixed_training_states
    from contextlib import nullcontext
    from .uniform_sampling import uniform_training_states

    # Match the original protocol's original-generator scramble caps/evaluation states.
    training = [
        dict(
            id=f"train_{i - 100}",
            family="random",
            perms=p,
            analysis=walk_analysis(raw[i], seed=10000 + i - 100)
            if i < 300
            else dict(diameter=est_diameter(c["n"], len(raw[i]))),
        )
        for i, p in enumerate(moves)
        if i >= 100
    ]
    test = [
        dict(
            id=f"development_{i}",
            family="random",
            perms=p,
            analysis=walk_analysis(raw[i], seed=i),
        )
        for i, p in enumerate(moves[:100])
    ]
    cfg = vi.Config(
        variant="relational",
        n=c["n"],
        steps=c["updates"],
        batch=c["batch"],
        lr=5e-4,
        target_every=100,
        rel_dim=128 * c["scale"],
        rel_layers=4,
        rel_heads=4,
        scramble_inverse=True,
        amp=True,
        seed=c["seed"],
        eval_every=2500,
        eval_sets=30,
    )
    factory = vi.make_net
    vi.make_net = lambda _: make_model(c)
    context = (
        use_mixed_training_states()
        if c["objective"]["uniform_fraction"] == 0.5
        else nullcontext()
    )
    sampler = vi.scramble
    if c["objective"]["uniform_fraction"] == 1:
        vi.scramble = uniform_training_states
    try:
        with context:
            result = vi.train(
                cfg,
                training,
                test,
                device=torch.device(device),
                checkpoint=TrainingCheckpoint(
                    output / "checkpoints", ident, stop, c["checkpoint_every"], 10
                ),
                eval_chunk=2048,
                value_chunk=c["value_chunk"],
            )
        weights = result.pop("state_dict")
        atomic_save(dict(model=weights, config=c), output / "model.pt")
        save_json(output / "metrics.json", result)
        save_json(
            output / "complete.json", dict(training_complete=True, updates=c["updates"])
        )
    finally:
        vi.make_net = factory
        vi.scramble = sampler


def load_model(c, path, device):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    # Accept release files, original raw state_dicts, and original model-only exports.
    if isinstance(obj, dict) and "model" in obj:
        weights = obj["model"]
    else:
        weights = obj
    net = make_model(c).to(device)
    net.load_state_dict(weights, strict=True)
    return net.eval()


def evaluate(c, checkpoint, cohort, width, output, device="cuda", batch_budget=8000):
    configure(device)
    stop = StopRequest()
    stop.install()
    cases = data.cohort(cohort)
    assert c["n"] == len(cases["starts"][0]), "Model and evaluation cohort sizes differ"
    net = load_model(c, checkpoint, device)
    depth = cases["depth"] if "depth" in cases else 96
    source = dict(
        sources=sources(),
        torch=torch.__version__,
        config=c,
        weights_sha256=digest(checkpoint),
        cohort_sha256=digest(ROOT / f"datasets/{cohort}.json.gz"),
        width=width,
        depth=depth,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = (
            json.loads(output.read_text())
            if output.exists()
            else dict(
                identity=source, lengths=[], nodes=[], seconds=0.0, complete=False
            )
        )
        assert r["identity"] == source
        sets = (
            [inverse_closed(p) for p in cases["sets"]]
            if c["inverses"]
            else cases["sets"]
        )
        batch = max(1, batch_budget // width)
        for start in range(len(r["lengths"]), len(cases["starts"]), batch):
            stop.check()
            end = min(start + batch, len(cases["starts"]))
            p, m = vi.pad_sets(
                [sets[i // cases["per_set"]] for i in range(start, end)], c["n"], device
            )
            states = torch.tensor(cases["starts"][start:end], device=device)
            t = time.monotonic()
            lengths, nodes = beam_search(
                net,
                states,
                p,
                m,
                width,
                depth,
                chunk=c["value_chunk"],
                check_stop=stop.check,
            )
            r["lengths"] += lengths.cpu().tolist()
            r["nodes"] += nodes.cpu().tolist()
            r["seconds"] += time.monotonic() - t
            save_json(output, r)
            print(f"{end}/{len(cases['starts'])} evaluated", flush=True)
        r.update(
            complete=True,
            solved=sum(x >= 0 for x in r["lengths"]),
            count=len(r["lengths"]),
            starts=cases["starts"],
            sets=cases["sets"],
            per_set=cases["per_set"],
        )
        save_json(output, r)
