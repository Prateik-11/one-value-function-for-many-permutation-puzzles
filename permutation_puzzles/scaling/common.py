import json, platform
import torch, numpy as np
from permutation_puzzles.io import digest, save_json, sources
from .config import DATA, SETTINGS, ARMS, RECIPE


def identity(arm, seed):
    prepared = json.loads((DATA / "prepared/manifest.json").read_text())
    assert digest(DATA / "prepared/pool.pt") == prepared["pool_tensor_sha256"]
    return dict(
        arm=arm,
        seed=seed,
        architecture=ARMS[arm],
        recipe=RECIPE,
        settings=SETTINGS,
        sources=sources(),
        data=prepared,
        runtime=dict(
            torch=torch.__version__,
            numpy=np.__version__,
            cuda=torch.version.cuda,
            python=platform.python_version(),
        ),
    )
