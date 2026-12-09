"""Paper architectures, with checkpoint-compatible tensor names."""

from torch import nn
from .fourier import CachedFourierNet, CachedSpectralRelNet
from .objectives import FourierValueNet
from .relnet import RelNet
from .transformer import PermutationTransformer
from .walk_moments import MomentRelNet
from .composition_attention import FourierPairNet
from .value_iteration import ValueNet


def make_model(config):
    name = config["model"]
    n = config["n"]
    if name == "fourier":
        model = FourierValueNet(n, config["objective"])
        if config.get("residual_blocks", 0):
            from .depth import DeepMLP

            for key in ("phi1", "phi2", "tok", "out"):
                setattr(
                    model, key, DeepMLP(getattr(model, key), config["residual_blocks"])
                )
        return model
    if name == "fourier_scalar":
        return CachedFourierNet(
            d=352 * config["scale"],
            d_pair=176 * config["scale"],
            order=2,
            sign=True,
            cross=True,
            distances=False,
            readout="sets",
        )
    if name == "relnet":
        return RelNet(d=128 * config["scale"], layers=4, heads=4)
    if name == "transformer":
        return PermutationTransformer(
            n=n,
            dim=128,
            layers=4,
            heads=4,
            intermediate=384,
            move_hidden=256,
            rope_base=10000.0,
        )
    if name == "moments":
        return MomentRelNet(d=128, layers=4, heads=4, d_pair=32, moment_width=32)
    if name in ("composition", "persistent_pairs"):
        return FourierPairNet(
            width=160,
            layers=4,
            heads=4,
            pair_channels=32,
            relation_width=32,
            pair_branch=name == "persistent_pairs",
        )
    if name in ("spectral", "spectral_distances"):
        return CachedSpectralRelNet(
            d=160,
            P=32,
            H=4,
            L=4,
            order=2,
            sign=True,
            cross=True,
            distances=name == "spectral_distances",
        )
    if name == "mlp":
        return ValueNet(n, "move_conditioned", 1024, 3, 256)
    raise ValueError(name)
