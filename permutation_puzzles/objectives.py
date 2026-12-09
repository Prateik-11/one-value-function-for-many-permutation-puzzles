"""FourierNet scalar and histogram heads with the existing production features."""

import torch
from torch import nn
from permutation_puzzles.fourier import CachedFourierNet, CachedForward, ProductionBank
from permutation_puzzles.fourier import TENSOR_FIELDS
from permutation_puzzles.operator_features import Tables
from permutation_puzzles.settings import MODEL, SETTINGS


class FourierValueNet(CachedFourierNet):
    def __init__(self, n, config):
        spec = {
            **MODEL,
            "d": MODEL["d"] * config["scale"],
            "d_pair": MODEL["d_pair"] * config["scale"],
            "distances": config["distances"],
        }
        super().__init__(**spec)
        self.histogram = config["loss"] == "hlgauss"
        self.pool = None
        self.bound_tables = None
        if self.histogram:
            bins = SETTINGS[f"n{n}_bins"]
            maximum = SETTINGS[f"n{n}_support"]
            self.out[-1] = nn.Linear(self.out[-1].in_features, bins)
            edges = torch.linspace(0, maximum, bins + 1)
            self.register_buffer("edges", edges)
            self.register_buffer("centers", (edges[:-1] + edges[1:]) / 2)

    def raw(self, s, p, m):
        if self.pool is None:
            return CachedForward.forward(self, s, p, m)
        features = self.features(s, self.pool.tables, self.pool.index(p))
        return self.read_features(s, *features)

    def forward(self, s, p, m):
        raw = self.raw(s, p, m)
        return (
            (raw.float().softmax(-1) * self.centers).sum(-1) if self.histogram else raw
        )

    def attach(self, p, m):
        self.pool = FixedPoolTables(self.bank, p, m)
        return self.pool


def hl_targets(y, edges):
    width = edges[1] - edges[0]
    sigma = SETTINGS["sigma_ratio"] * width
    z = (edges[None] - y.clamp(edges[0], edges[-1])[:, None]) / (sigma * 2**0.5)
    masses = (torch.erf(z[:, 1:]) - torch.erf(z[:, :-1])) / 2
    return masses / masses.sum(-1, keepdim=True)


def regression_loss(pred, y, kind, tau):
    delta = pred - y
    if kind == "expectile":
        # Underprediction receives tau, not 1-tau.
        return (torch.where(delta < 0, tau, 1 - tau) * delta.square()).mean()
    assert kind in ("mse", "exact")
    return delta.square().mean()


class FixedPoolTables:
    """Preallocate once, avoiding the reference builder's double-memory concatenation.

    Identical FP32 analytical features; large-memory GPUs can cache the full n16 pool.
    The 64-set bank block remains unchanged, preserving analytical reduction order.
    """

    @torch.no_grad()
    def __init__(self, bank, p, m):
        self.moves = p.shape[1]
        self.n = p.shape[-1]
        first = bank(p[:64], m[:64])
        fields = {}
        for name in TENSOR_FIELDS:
            value = getattr(first, name)
            fields[name] = (
                None
                if value is None
                else torch.empty(
                    (len(p), *value.shape[1:]), dtype=value.dtype, device=p.device
                )
            )
        self.tables = Tables(first.n, first.ks, **fields)
        for start in range(0, len(p), 64):
            block = (
                first
                if start == 0
                else bank(p[start : start + 64], m[start : start + 64])
            )
            for name in TENSOR_FIELDS:
                value = getattr(block, name)
                if value is not None:
                    getattr(self.tables, name)[start : start + len(value)].copy_(value)
        self.coefficients = torch.randint(
            1,
            2**62,
            (self.moves * self.n,),
            generator=torch.Generator().manual_seed(2026),
            dtype=torch.int64,
        ).to(p.device)
        self.keys, self.order = (
            (p.reshape(len(p), -1) * self.coefficients).sum(-1).sort()
        )
        self.bytes = sum(
            v.numel() * v.element_size() for v in fields.values() if v is not None
        )

    def index(self, p):
        if p.shape[1] < self.moves:
            identity = torch.arange(self.n, device=p.device).expand(
                len(p), self.moves - p.shape[1], self.n
            )
            p = torch.cat([p, identity], dim=1)
        assert p.shape[1] == self.moves and p.shape[-1] == self.n
        hashes = (p.reshape(len(p), -1) * self.coefficients).sum(-1)
        positions = torch.searchsorted(self.keys, hashes).clamp(max=len(self.keys) - 1)
        if not torch.equal(self.keys[positions], hashes):
            raise KeyError("Move set absent from certified analytical pool")
        return self.order[positions]
