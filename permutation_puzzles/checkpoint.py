"""Atomic, bounded checkpoints for interruptible training."""

from __future__ import annotations

import os
import random
import signal
from pathlib import Path

import numpy as np
import torch


class InterruptedRun(Exception):
    """A requested interruption, distinct from a failed experiment."""


class StopRequest:
    def __init__(self):
        self.requested = False

    def install(self):
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._handle)

    def _handle(self, signum, frame):
        # Never serialize tensors in a signal handler or interrupt an optimizer update.
        self.requested = True

    def check(self):
        if self.requested:
            raise InterruptedRun("Checkpointed run interrupted; ready to resume")


def atomic_save(value, path: Path):
    """Replace one checkpoint only after its sibling temporary file is durable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def load_checkpoint(path: Path):
    # These are our own full training checkpoints, including RNG/optimizer state.
    return torch.load(path, map_location="cpu", weights_only=False)


class TrainingCheckpoint:
    def __init__(
        self,
        directory: Path,
        identity: dict,
        stop: StopRequest,
        every_steps: int = 100,
        eval_group_size: int = 10,
    ):
        if every_steps < 1 or eval_group_size < 1:
            raise ValueError(
                "Checkpoint intervals and evaluation groups must be positive"
            )
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "latest.pt"
        self.identity, self.stop = identity, stop
        self.every_steps, self.eval_group_size = every_steps, eval_group_size

    def load(self, config):
        if not self.path.exists():
            return None
        state = load_checkpoint(self.path)
        if (
            state["version"] != 1
            or state["identity"] != self.identity
            or state["config"] != config
        ):
            raise ValueError(
                "Checkpoint config/input/source mismatch; use a new run directory"
            )
        return state

    def save(self, state, generator, rng):
        state = {
            **state,
            "version": 1,
            "identity": self.identity,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else [],
                "generator": generator.get_state(),
                "numpy": rng.bit_generator.state,
                "numpy_global": np.random.get_state(),
                "python": random.getstate(),
            },
        }
        atomic_save(state, self.path)

    @staticmethod
    def restore_rng(state, generator, rng):
        saved = state["rng"]
        torch.set_rng_state(saved["torch"])
        if saved["cuda"]:
            torch.cuda.set_rng_state_all(saved["cuda"])
        generator.set_state(saved["generator"])
        rng.bit_generator.state = saved["numpy"]
        np.random.set_state(saved["numpy_global"])
        random.setstate(saved["python"])

    def evaluate(self, net, sets, device, label, **kwargs):
        """Persist evaluation groups so interruptions do not repeat a whole evaluation."""
        from permutation_puzzles.value_iteration import evaluate

        path = self.directory / f"evaluation_{label[1]}.pt"
        rows = []
        ids = [s["id"] for s in sets]
        if path.exists():
            saved = load_checkpoint(path)
            if saved["label"] == label:
                if saved["ids"] != ids:
                    raise ValueError("Evaluation inputs changed while resuming")
                rows = saved["rows"]
        for start in range(len(rows), len(sets), self.eval_group_size):
            self.stop.check()
            rows.extend(
                evaluate(
                    net,
                    sets[start : start + self.eval_group_size],
                    device,
                    check_stop=self.stop.check,
                    **kwargs,
                )
            )
            atomic_save({"label": label, "ids": ids, "rows": rows}, path)
        self.stop.check()
        return rows
