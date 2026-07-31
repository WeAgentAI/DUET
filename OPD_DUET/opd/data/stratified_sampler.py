from __future__ import annotations

from collections import defaultdict
from typing import Iterator, List, Optional, Sequence

import torch
from torch.utils.data import Sampler


class StratifiedBucketSampler(Sampler[int]):
    def __init__(
        self,
        buckets: Sequence[str],
        num_replicas: int = 1,
        seed: int = 0,
    ):
        self.buckets: List[str] = list(buckets)
        self.n = len(self.buckets)
        self.num_replicas = max(1, int(num_replicas))
        self.seed = int(seed)
        self.epoch = 0

        by_bucket: defaultdict = defaultdict(list)
        for i, b in enumerate(self.buckets):
            by_bucket[b].append(i)
        self._by_bucket = dict(by_bucket)
        self._names = sorted(self._by_bucket.keys())

        # Decide fallback once at construction — rank 0 will log this.
        counts = [len(self._by_bucket[b]) for b in self._names]
        self._fallback = (
            len(self._names) <= 1
            or any(c == 0 for c in counts)
            or (self.num_replicas > 1 and min(counts) < self.num_replicas)
        )

    # -- Trainer / DistributedSampler-style API ----------------------------
    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n

    def stats(self) -> dict:
        return {
            "n": self.n,
            "counts": {b: len(self._by_bucket[b]) for b in self._names},
            "fractions": {
                b: (len(self._by_bucket[b]) / self.n if self.n else 0.0)
                for b in self._names
            },
            "fallback": self._fallback,
            "num_replicas": self.num_replicas,
        }

    # -- Iteration ---------------------------------------------------------
    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        if self._fallback:
            perm = torch.randperm(self.n, generator=g).tolist()
            yield from perm
            return

        # Small deterministic phase per bucket to break ties without
        # correlating across epochs.
        # Range chosen far below 1/(2*max_bucket_size) so it never crosses a
        # midpoint boundary.
        phase_step = 1.0 / (self.n * 4 + 1)

        events: List[tuple] = []  # (pos, tie_break, idx)
        for bi, name in enumerate(self._names):
            idxs = self._by_bucket[name]
            n_b = len(idxs)
            # Shuffle within bucket per-epoch.
            perm = torch.randperm(n_b, generator=g).tolist()
            base_phase = (bi + 1) * phase_step
            for k, p in enumerate(perm):
                pos = (k + 0.5) / n_b + base_phase
                # tie_break stabilizes sort when floats coincide (shouldn't,
                # given phase_step, but cheap insurance).
                events.append((pos, bi, idxs[p]))

        events.sort(key=lambda e: (e[0], e[1]))
        for _pos, _tb, idx in events:
            yield idx
