import copy, json
from pathlib import Path
import pytest
import torch
from permutation_puzzles.io import ROOT
from permutation_puzzles.models import make_model
from permutation_puzzles.value_iteration import pad_sets, successors, value_of
from permutation_puzzles.inverse_moves import inverse_closed
from permutation_puzzles.uniform_sampling import validate_uniform_move_sets
from permutation_puzzles.objectives import hl_targets
from permutation_puzzles.search import beam_search


def test_solvability_rejects_proper_subgroup():
    with pytest.raises(ValueError):
        validate_uniform_move_sets([{"perms": [[1, 2, 0]]}], 3)
    validate_uniform_move_sets([{"perms": [[1, 2, 0], [1, 0, 2]]}], 3)


def test_move_orientation_and_goal_anchor():
    p, m = pad_sets([[[1, 2, 3, 0], [1, 0, 2, 3]]], 4, "cpu")
    s = torch.tensor([[2, 3, 0, 1]])
    assert torch.equal(successors(s, p)[0, 0], s[0, p[0, 0]])

    class Constant(torch.nn.Module):
        def forward(self, s, p, m):
            return torch.ones(len(s)) * 9

    assert value_of(Constant(), torch.arange(4)[None], p, m).item() == 0
    lengths, _ = beam_search(Constant(), s, p, m, 16, 8)
    assert lengths.item() == 2


def test_histogram_normalization():
    edges = torch.linspace(0, 50, 52)
    mass = hl_targets(torch.tensor([0.0, 1.0, 25.0, 50.0, 100.0]), edges)
    assert torch.allclose(mass.sum(-1), torch.ones(5))
    assert torch.isfinite(mass).all() and (mass >= 0).all()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("fourier_scalar", 1067617),
        ("fourier_hl_gauss_lipschitz", 1102867),
        ("relnet", 1060625),
        ("transformer", 971137),
        ("moments", 1061138),
        ("composition", 1036945),
        ("persistent_pairs", 1216273),
        ("spectral", 996753),
        ("spectral_distances", 997265),
        ("depth_2", 4213139),
        ("depth_4", 7323411),
    ],
)
def test_model_counts(name, expected):
    c = json.loads((ROOT / f"configs/{name}.json").read_text())
    model = make_model(c)
    assert sum(p.numel() for p in model.parameters()) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training test")
def test_training_checkpoint_resume(tmp_path, monkeypatch):
    import permutation_puzzles.experiment as e
    from permutation_puzzles.checkpoint import StopRequest, InterruptedRun

    c = json.loads((ROOT / "configs/smoke.json").read_text())
    e.train(c, tmp_path / "continuous")

    class Interrupt(StopRequest):
        def __init__(self):
            super().__init__()
            self.checks = 0

        def check(self):
            self.checks += 1
            if self.checks == 2:
                raise InterruptedRun("test interruption")

    monkeypatch.setattr(e, "StopRequest", Interrupt)
    with pytest.raises(InterruptedRun):
        e.train(c, tmp_path / "resumed")
    monkeypatch.setattr(e, "StopRequest", StopRequest)
    e.train(c, tmp_path / "resumed")
    a = torch.load(tmp_path / "continuous/model.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/model.pt", weights_only=True)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


def test_prepared_heuristic_matches_reference():
    import numpy as np
    from permutation_puzzles.heuristic_features import PreparedFourierFeatures
    from permutation_puzzles.return_traces import FourierContext

    moves = [[1, 2, 3, 0], [1, 0, 2, 3]]
    states = torch.tensor([[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]])
    p, m = pad_sets([moves] * 3, 4, "cpu")
    model = PreparedFourierFeatures([moves])
    expected = torch.tensor(FourierContext(moves).features(states.numpy()))
    assert torch.allclose(model(states, p, m), expected, atol=2e-5, rtol=2e-5)


def test_indistinguishability_certificate():
    import numpy as np
    from permutation_puzzles.indistinguishability import (
        construct,
        explicit_generators,
        is_alias,
        distance_certificate,
    )
    from permutation_puzzles.relnet import RelNet

    moves, _ = explicit_generators(24)
    far, _ = construct(24, maximize_potential=True)
    near = (np.arange(24) - 2) % 24
    assert is_alias(near, moves) and is_alias(far, moves)
    assert np.array_equal(near[moves[0]][moves[0]], np.arange(24))
    assert distance_certificate(far)["distance_lower_bound"] == 42
    torch.manual_seed(10)
    model = RelNet(128, 4, 4).eval()
    p, m = pad_sets([moves.tolist()] * 2, 24, "cpu")
    with torch.no_grad():
        values = model(torch.tensor(np.stack([near, far])), p, m)
    assert torch.allclose(values[:1], values[1:], atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training test")
def test_original_recipe_runs(tmp_path, monkeypatch):
    import numpy as np
    import permutation_puzzles.experiment as e

    def small_analysis(moves, seed):
        # Keep this optimizer/resume integration test small; scientific evaluation is separate.
        inv = np.argsort(moves[0]).tolist()
        return dict(
            diameter=5,
            eval_states=[inv, inv],
            eval_dist=[1, 1],
            eval_uniform=[False, True],
        )

    monkeypatch.setattr(e, "walk_analysis", small_analysis)
    c = json.loads((ROOT / "configs/relnet.json").read_text())
    c.update(training_sets=2, updates=2, batch=8, checkpoint_every=1)
    e.train(c, tmp_path / "original")
    assert json.loads((tmp_path / "original/complete.json").read_text())["updates"] == 2
    assert (tmp_path / "original/checkpoints/latest.pt").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA search test")
def test_resumable_evaluation(tmp_path, monkeypatch):
    import permutation_puzzles.experiment as e
    from permutation_puzzles.data import cohort

    cases = cohort("development")
    moves = cases["sets"][0]
    starts = [torch.tensor(moves[0]).argsort().tolist(), list(range(16))]
    monkeypatch.setattr(
        e.data, "cohort", lambda _: dict(sets=[moves], starts=starts, per_set=2)
    )
    c = json.loads((ROOT / "configs/relnet.json").read_text())
    checkpoint = tmp_path / "weights.pt"
    torch.save(dict(model=make_model(c).state_dict(), config=c), checkpoint)
    output = tmp_path / "eval.json"
    e.evaluate(c, checkpoint, "development", 2, output, batch_budget=1)
    r = json.loads(output.read_text())
    assert r["complete"] and r["lengths"] == [1, 0]
    e.evaluate(c, checkpoint, "development", 2, output, batch_budget=1)
    assert json.loads(output.read_text()) == r


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scaling test")
def test_scaling_update_and_validation(tmp_path, monkeypatch):
    import copy
    from permutation_puzzles.scaling import optimization as opt
    from permutation_puzzles.scaling.model import DepthNet
    from permutation_puzzles.data import pool
    from permutation_puzzles.move_sets import est_diameter
    from permutation_puzzles.plotting import scaling_curves

    raw = pool(16, 2)
    moves = [inverse_closed(p) for p in raw]
    p, m = pad_sets(moves, 16, "cuda")
    net = DepthNet("depth2").cuda()
    target = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=5e-4)
    monkeypatch.setitem(opt.S, "microbatch", 4)
    monkeypatch.setitem(opt.S, "probe_per_set", 4)
    data = dict(
        p=p,
        m=m,
        diam=torch.tensor([est_diameter(16, len(x)) for x in raw], device="cuda"),
        training_count=len(raw),
    )
    metrics = opt.update(net, target, optimizer, data, 0, 0, 1e-6, batch=8)
    assert metrics["total"] > 0 and metrics["uniform_fraction"] == 0.5
    bank = dict(
        states=torch.stack([torch.randperm(16, device="cuda") for _ in range(8)]),
        ids=torch.tensor([0] * 4 + [1] * 4, device="cuda"),
        neighbor=torch.zeros(8, device="cuda", dtype=torch.long),
        uniform=torch.tensor([True, False] * 4, device="cuda"),
    )
    val, yt = opt.evaluate_probe(net, target, data, bank, None)
    assert val["total"] > 0 and len(val["per_set"]["total"]) == 2
    scaling_curves(
        dict(validations=[dict(step=1, validation=val, train_probe=val)]),
        tmp_path / "curves.pdf",
    )
    assert (tmp_path / "curves.pdf").stat().st_size > 1000
