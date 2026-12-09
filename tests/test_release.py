"""Protocol checks for the paper's factorial, continuations and appendix runners."""

import json, copy, io
import numpy as np
import pytest
import torch
from permutation_puzzles.io import ROOT
from permutation_puzzles.checkpoint import StopRequest, InterruptedRun


def test_recorded_factorial_reproduces_paper_intervals():
    from permutation_puzzles.summarize import factorial

    table, effects = factorial(
        json.loads((ROOT / "results/search_results.json").read_text())
    )
    expected = json.loads((ROOT / "results/factorial_effects.json").read_text())
    for key in effects:
        for metric in effects[key]:
            np.testing.assert_allclose(
                effects[key][metric], expected[key][metric], atol=1e-10
            )
    assert table[1]["seeds"] == pytest.approx([85.5, 84.7, 85.0])
    assert table[5]["seeds"] == pytest.approx([1.0, 1.3, 1.5])


def test_hard_classification_matches_fresh_cohort():
    from permutation_puzzles.data import load_json
    from permutation_puzzles.continuation import hard_move_sets

    cases = load_json(ROOT / "datasets/fresh.json.gz")
    expected = load_json(ROOT / "datasets/fresh_features.json")
    hard = hard_move_sets(cases["sets"])
    assert sum(hard) == 141
    assert hard == [x["fine_control_depth"] not in (1, 2) for x in expected]


def test_hard_continuation_has_both_exact_mixtures():
    from permutation_puzzles.continuation import ContinuationSampler
    from permutation_puzzles.data import load_json
    from permutation_puzzles.inverse_moves import inverse_closed
    from permutation_puzzles.value_iteration import pad_sets

    raw = load_json(ROOT / "datasets/fresh.json.gz")["sets"][:20]
    sampler = ContinuationSampler(
        dict(source_updates=20000, sampling="hard_balanced"), raw, training_first=0
    )
    p, m = pad_sets([inverse_closed(x) for x in raw], 16, "cpu")
    args = (p, m, torch.full((len(p),), 13), {}, 7, 20000, 0, 100)
    a = sampler(*args)
    b = sampler(*args)
    assert sum(i in sampler.hard for i in a[1].tolist()) == 50
    assert int(a[3].sum()) == 50
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_replay_mixture_overrides_ramping_uniform_fraction():
    from permutation_puzzles.replay import replay_sample
    from permutation_puzzles.value_iteration import pad_sets
    from permutation_puzzles.inverse_moves import inverse_closed

    p, m = pad_sets([inverse_closed([[1, 2, 3, 0], [1, 0, 2, 3]])] * 102, 4, "cpu")
    c = json.loads((ROOT / "configs/replay.json").read_text())["objective"]
    sample = replay_sample(p, m, torch.full((102,), 4), c, 5000, 20000, 0, 100)
    assert int(sample[3].sum()) == 50


def test_instance_adaptation_resumes_walker_states(tmp_path):
    from permutation_puzzles.instance_training import run
    from permutation_puzzles.supplementary_checkpoint import Progress

    cfg = dict(variant="move_conditioned", n=4, hidden=16, layers=2, move_dim=8)
    moves = [[1, 2, 3, 0], [1, 0, 2, 3]]
    kw = dict(
        steps=3,
        batch=8,
        walkers=16,
        walk_init=3,
        eval_every=1,
        eval_states=2,
        final_states=2,
        eval_width=1,
        final_widths=(1,),
        device=torch.device("cpu"),
        log=lambda *_: None,
    )
    a = run(cfg, moves, None, **kw)

    class Interrupt(StopRequest):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def check(self):
            self.calls += 1
            if self.calls == 2:
                raise InterruptedRun("test")

    path = tmp_path / "latest.pt"
    with pytest.raises(InterruptedRun):
        run(cfg, moves, None, **kw, progress=Progress(path, Interrupt(), interval=1))
    b = run(cfg, moves, None, **kw, progress=Progress(path, StopRequest(), interval=1))
    wa = torch.load(io.BytesIO(a["weights"]), weights_only=True)
    wb = torch.load(io.BytesIO(b["weights"]), weights_only=True)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_recorded_memorization_labels_and_decisions():
    from permutation_puzzles.memorization import decisions
    from permutation_puzzles.value_iteration import pad_sets
    from permutation_puzzles.exact_distances import distance_tables, rank_t
    from types import SimpleNamespace

    p, m = pad_sets([[[1, 2, 3, 0], [1, 0, 2, 3]]] * 2, 4, "cpu")
    labels = distance_tables(p, m, chunk=1)

    class Oracle(torch.nn.Module):
        def forward(self, s, p, m):
            return labels[0, rank_t(s)].float()

    pool = SimpleNamespace(p=p, m=m, labels=labels)
    r = decisions(
        Oracle(), pool, torch.tensor([[1, 0, 2, 3], [2, 0, 1, 3]]), torch.tensor([0, 1])
    )
    assert r["all"]["rmse"] == 0 and r["all"]["step_accuracy"] == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Exact n9 labels and diagnostics"
)
def test_memorization_optimizer_and_fresh_state_diagnostic(tmp_path):
    from permutation_puzzles.memorization import run

    c = json.loads(
        (ROOT / "configs/supplementary/memorization_lr5e-04.json").read_text()
    )
    c.update(updates=2, batch=8, microbatch=4, log_every=1, probe_every=1000)
    run(c, tmp_path, "cuda", StopRequest())
    r = json.loads((tmp_path / "results.json").read_text())
    assert np.isfinite(r["recorded_scalar_rmse"])
    assert r["fresh_unseen_sets"]["all"]["count"] == 4096


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Small-puzzle optimizer integration"
)
def test_small_puzzle_training(tmp_path, monkeypatch):
    import gzip, hashlib
    from permutation_puzzles import small_puzzles as sp
    from permutation_puzzles.data import load_json

    original = load_json(ROOT / "datasets/n8_support3.json.gz")
    bank = dict(candidates=original["candidates"][:2], test=original["test"][:1])
    dataset = tmp_path / "datasets"
    dataset.mkdir()
    path = dataset / "n8_support3.json.gz"
    path.write_bytes(gzip.compress(json.dumps(bank).encode(), mtime=0))
    (dataset / "manifest.json").write_text(
        json.dumps({path.name: hashlib.sha256(path.read_bytes()).hexdigest()})
    )
    monkeypatch.setattr(sp, "ROOT", tmp_path)
    c = json.loads((ROOT / "configs/supplementary/relnet_bellman_n8.json").read_text())
    c.update(training_sets=2, analyze_training_sets=2)
    c["config"].update(
        steps=2, batch=8, rel_dim=16, rel_layers=1, eval_every=1, eval_sets=1
    )
    output = tmp_path / "run"
    output.mkdir()
    sp.run_small(c, output, "cuda", StopRequest(), dict(config=c))
    assert (output / "model.pt").exists() and (output / "results.json").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA optimizer and recovery")
def test_continuation_restores_full_state_and_resumes(tmp_path, monkeypatch):
    from permutation_puzzles import experiment as e

    c = json.loads((ROOT / "configs/smoke.json").read_text())
    e.train(c, tmp_path / "base")
    c["continuation"] = dict(
        checkpoint=str(tmp_path / "base/latest.pt"),
        source_updates=c["updates"],
        sampling="uniform",
    )
    e.train(c, tmp_path / "uninterrupted")

    class Interrupt(StopRequest):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def check(self):
            self.calls += 1
            if self.calls == 2:
                raise InterruptedRun("test")

    monkeypatch.setattr(e, "StopRequest", Interrupt)
    with pytest.raises(InterruptedRun):
        e.train(c, tmp_path / "resumed")
    monkeypatch.setattr(e, "StopRequest", StopRequest)
    e.train(c, tmp_path / "resumed")
    a = torch.load(tmp_path / "uninterrupted/model.pt", weights_only=True)["model"]
    b = torch.load(tmp_path / "resumed/model.pt", weights_only=True)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    base = torch.load(tmp_path / "base/model.pt", weights_only=True)["model"]
    assert any(not torch.equal(a[k], base[k]) for k in a)


SMALL = dict(
    batch=8,
    n_seen=2,
    per_shell_state=1,
    per_shell_search=1,
    uniform_per_set=2,
    widths=(1,),
    seen_widths=(1,),
    log_every=1,
    table_chunk=1,
    rank_parents=4,
    con_parents=2,
    ce_extra_decodes=(),
    num_classes=None,
)


@pytest.mark.parametrize(
    "kind,arm",
    [
        ("exact", "fourier_exact"),
        ("exact", "fourier_vi"),
        ("exact", "fourier_exact_film"),
        ("exact", "hyper_exact"),
        ("exact", "fourier_exact_ce_4x"),
        ("contrastive", "ce_rnc"),
        ("cycle", "fourier_exact_ce_cyc"),
    ],
)
def test_appendix_optimizer_and_evaluation(kind, arm):
    from permutation_puzzles import exact_experiments as exact
    from permutation_puzzles.supplementary import load_pool
    from permutation_puzzles.uniform_sampling import validate_uniform_move_sets

    pool = exact.make_pool(4, 8, 9, k_max=3)
    validate_uniform_move_sets([dict(perms=p) for p in pool], 4)
    if kind == "contrastive":
        from permutation_puzzles.contrastive import run_arm
    else:
        if kind == "cycle":
            from permutation_puzzles.cycle_features import register

            register()
        run_arm = exact.run_arm
    r = run_arm(arm, pool, 2, 2, SMALL, torch.device("cpu"), log=lambda *_: None)
    assert r["history"] and np.isfinite(r["history"][-1]["loss"])
    weights = torch.load(
        io.BytesIO(r["weights"]), map_location="cpu", weights_only=True
    )
    assert all(torch.isfinite(v).all() for v in weights.values())


def test_exact_training_resume_is_bitwise(tmp_path):
    from permutation_puzzles.exact_experiments import make_pool, run_arm
    from permutation_puzzles.supplementary_checkpoint import Progress

    pool = make_pool(4, 8, 11, k_max=3)
    device = torch.device("cpu")
    a = run_arm("fourier_exact", pool, 2, 3, SMALL, device, log=lambda *_: None)

    class Interrupt(StopRequest):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def check(self):
            self.calls += 1
            if self.calls == 2:
                raise InterruptedRun("test")

    path = tmp_path / "latest.pt"
    with pytest.raises(InterruptedRun):
        run_arm(
            "fourier_exact",
            pool,
            2,
            3,
            SMALL,
            device,
            log=lambda *_: None,
            progress=Progress(path, Interrupt(), interval=1),
        )
    b = run_arm(
        "fourier_exact",
        pool,
        2,
        3,
        SMALL,
        device,
        log=lambda *_: None,
        progress=Progress(path, StopRequest(), interval=1),
    )
    wa = torch.load(io.BytesIO(a["weights"]), weights_only=True)
    wb = torch.load(io.BytesIO(b["weights"]), weights_only=True)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


@pytest.mark.parametrize("flags", [True, False])
def test_staged_model_can_train_and_reload(flags):
    from permutation_puzzles.exact_experiments import make_pool
    from permutation_puzzles.staged import train_stage, _load
    from permutation_puzzles.value_iteration import pad_sets

    pool = make_pool(4, 8, 9, k_max=3)
    r = train_stage(
        0,
        pool,
        2,
        2,
        dict(
            batch=8,
            table_chunk=1,
            proj_chunk=4,
            log_every=1,
            diag_per_set=2,
            diag_walk=3,
            stage_flags=flags,
        ),
        torch.device("cpu"),
        log=lambda *_: None,
    )
    p, m = pad_sets(pool[:2], 4, "cpu")
    net = _load(
        r["weights"],
        r["num_classes"],
        4,
        p,
        m,
        torch.device("cpu"),
        cur=r["pieces"] if flags else None,
        prev=r["prev"] if flags else None,
    )
    assert torch.isfinite(net(torch.tensor([[1, 0, 2, 3], [0, 1, 2, 3]]), p, m)).all()
