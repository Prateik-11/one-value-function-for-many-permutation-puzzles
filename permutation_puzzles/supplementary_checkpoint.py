"""Update-boundary recovery for the exact-distance training protocols."""

import torch
from .checkpoint import atomic_save, load_checkpoint


class Progress:
    def __init__(self, path, stop, interval=100):
        self.path, self.stop, self.interval = path, stop, interval
        self.start = 0
        self.extra = lambda: {}
        self.restored_extra = None

    def restore(self, net, target, optimizer, generator, history):
        self.net, self.target, self.optimizer = net, target, optimizer
        self.generator, self.history = generator, history
        if self.path.exists():
            r = load_checkpoint(self.path)
            net.load_state_dict(r["model"])
            if target is not None:
                target.load_state_dict(r["target"])
            optimizer.load_state_dict(r["optimizer"])
            generator.set_state(r["generator"])
            torch.set_rng_state(r["rng"])
            if next(net.parameters()).is_cuda:
                torch.cuda.set_rng_state_all(r["cuda_rng"])
            history.clear()
            history.extend(r["history"])
            self.restored_extra = r["extra"]
            self.start = r["step"]
        return self.start

    def boundary(self, step, final=False):
        if step % self.interval == 0 or self.stop.requested or final:
            atomic_save(
                dict(
                    step=step,
                    model=self.net.state_dict(),
                    target=None if self.target is None else self.target.state_dict(),
                    optimizer=self.optimizer.state_dict(),
                    generator=self.generator.get_state(),
                    history=self.history,
                    extra=self.extra(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all()
                    if next(self.net.parameters()).is_cuda
                    else [],
                ),
                self.path,
            )
        self.stop.check()
