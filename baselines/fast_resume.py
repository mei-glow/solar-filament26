from itertools import islice

from torch.utils.data import Sampler
from mmengine.runner.loops import IterBasedTrainLoop


class _SkipFirstEpochSampler(Sampler):
    """Skip sample indices once, without loading skipped images."""

    def __init__(self, base, skip):
        self.base = base
        self.skip = skip
        self.dataset = base.dataset

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        iterator = iter(self.base)
        skip = self.skip
        self.skip = 0
        return islice(iterator, skip, None)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)


class _VirtualAdvance:
    def __init__(self, iterator, steps):
        self.iterator = iterator
        self.steps = steps

    def __iter__(self):
        return self

    def __next__(self):
        if self.steps:
            self.steps -= 1
            return None
        return next(self.iterator)


def install_fast_resume():
    original_run = IterBasedTrainLoop.run

    if getattr(original_run, "_ml26_fast_resume", False):
        return

    def patched_run(self):
        if self._iter > 0:
            loader = self.dataloader
            batch_sampler = loader.batch_sampler
            sampler = getattr(batch_sampler, "sampler", None)

            if (type(sampler).__name__ != "DefaultSampler"
                    or type(batch_sampler).__name__ != "AspectRatioBatchSampler"
                    or batch_sampler.batch_size != 1
                    or not hasattr(sampler, "set_epoch")
                    or len(loader) == 0):
                raise RuntimeError(
                    "Unsupported fast-resume sampler configuration"
                )

            restored_iter = self._iter
            epoch, offset = divmod(restored_iter, len(loader))

            # Force a fresh PyTorch dataloader iterator.
            # In particular, discard persistent-worker prefetch state.
            old_iterator = getattr(loader, "_iterator", None)
            if old_iterator is not None:
                old_iterator._shutdown_workers()
                loader._iterator = None

            sampler.set_epoch(epoch)
            batch_sampler._aspect_ratio_buckets = [[], []]
            batch_sampler.sampler = _SkipFirstEpochSampler(
                sampler, offset
            )

            wrapper = self.dataloader_iterator
            wrapper._epoch = epoch
            wrapper._iterator = iter(loader)

            self.dataloader_iterator = _VirtualAdvance(
                wrapper, restored_iter
            )

            print(
                f"FAST RESUME READY: iter={restored_iter} "
                f"epoch={epoch} offset={offset}",
                flush=True,
            )

        return original_run(self)

    patched_run._ml26_fast_resume = True
    IterBasedTrainLoop.run = patched_run
