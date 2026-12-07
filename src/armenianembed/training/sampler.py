import random
from collections import defaultdict

from torch.utils.data import Sampler


class UniquePassageBatchSampler(Sampler):
    def __init__(
        self,
        passage_ids,
        query_types,
        batch_size: int,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        self.groups = defaultdict(list)

        for index, (passage_id, query_type) in enumerate(
            zip(passage_ids, query_types)
        ):
            self.groups[query_type].append((passage_id, index))

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        batches = []

        for query_type, samples in self.groups.items():
            samples = samples.copy()
            rng.shuffle(samples)

            for start in range(0, len(samples), self.batch_size):
                batch = samples[start:start + self.batch_size]
                indices = [index for _, index in batch]
                batches.append(indices)

        rng.shuffle(batches)

        yield from batches

    def __len__(self):
        return sum(
            (len(samples) + self.batch_size - 1) // self.batch_size
            for samples in self.groups.values()
        )