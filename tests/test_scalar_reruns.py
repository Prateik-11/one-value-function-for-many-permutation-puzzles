"""Original-optimizer rerun protocol, provenance and recovery checks."""

import json
import numpy as np
import pytest
import torch
from permutation_puzzles.io import ROOT
from permutation_puzzles import experiment
from permutation_puzzles.summarize import scalar_reruns


def test_scalar_reruns_are_separate_from_historical_checkpoint():
    configs = [
        json.loads((ROOT / f"configs/fourier_scalar_seed{s}.json").read_text())
        for s in range(3)
    ]
    for seed, c in enumerate(configs):
        assert c["seed"] == seed and c["recipe"] == "paired"
        assert c["model"] == "fourier" and not c["objective"]["stable_targets"]
        assert c["objective"]["loss"] == "mse" and c["objective"]["lipschitz"] == 0
        assert {**c, "seed": 0} == configs[0]
    original = json.loads((ROOT / "configs/fourier_scalar.json").read_text())
    assert original["recipe"] == "original"
    records = json.loads((ROOT / "results/search_results.json").read_text())
    historical = [
        r
        for r in records
        if (r["model"], r["cohort"], r["beam"])
        == ("fourier_scalar", "development", 512)
    ]
    assert len(historical) == 1 and historical[0]["solved"] == 799
    for r in records:
        if r["model"] in (
            "fourier_scalar_seed0",
            "fourier_scalar_seed1",
            "fourier_scalar_seed2",
        ):
            assert r["solved"] == sum(x >= 0 for x in r["lengths"])
            assert len(r["lengths"]) == len(r["nodes"]) == r["count"] == 1000
            assert json.loads((ROOT / r["config"]).read_text())["seed"] == r["seed"]
    summary = scalar_reruns(records)
    assert summary[-1]["seeds"] == [76.3, 77.9, 72.6]
    assert summary[-1]["mean_percent"] == pytest.approx(75.6)
    assert summary[-1]["sample_sd_percent"] == pytest.approx(
        np.std([76.3, 77.9, 72.6], ddof=1)
    )


@pytest.mark.parametrize(
    "stable,optimizer_type,weight_decay",
    [(False, torch.optim.Adam, 0), (True, torch.optim.AdamW, 1e-4)],
)
def test_optimizer_control(stable, optimizer_type, weight_decay):
    net = torch.nn.Linear(2, 1)
    opt = experiment.make_optimizer(net, dict(stable_targets=stable))
    assert type(opt) is optimizer_type
    assert opt.param_groups[0]["weight_decay"] == weight_decay
    assert opt.param_groups[0]["lr"] == 5e-4


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA original-optimizer training"
)
def test_paired_scalar_training_and_resume(tmp_path, monkeypatch):
    from permutation_puzzles.checkpoint import (
        StopRequest,
        InterruptedRun,
        load_checkpoint,
    )

    c = json.loads((ROOT / "configs/fourier_scalar_seed0.json").read_text())
    c.update(
        updates=2,
        batch=8,
        microbatch=4,
        training_sets=2,
        checkpoint_every=1,
        log_every=1,
    )
    experiment.train(c, tmp_path / "continuous")

    class Interrupt(StopRequest):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def check(self):
            self.calls += 1
            if self.calls == 2:
                raise InterruptedRun("test interruption")

    monkeypatch.setattr(experiment, "StopRequest", Interrupt)
    with pytest.raises(InterruptedRun):
        experiment.train(c, tmp_path / "resumed")
    monkeypatch.setattr(experiment, "StopRequest", StopRequest)
    experiment.train(c, tmp_path / "resumed")
    a = load_checkpoint(tmp_path / "continuous/latest.pt")
    b = load_checkpoint(tmp_path / "resumed/latest.pt")
    assert a["step"] == b["step"] == 2
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert all(torch.equal(a["target"][k], b["target"][k]) for k in a["target"])
    for opt in (a["optimizer"], b["optimizer"]):
        assert opt["param_groups"][0]["lr"] == 5e-4
        assert opt["param_groups"][0]["weight_decay"] == 0
        assert all(int(v["step"]) == 2 for v in opt["state"].values())
