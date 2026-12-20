"""Worker-independent epoch/sample seeding for Experiment 9B."""
import hashlib
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from galaxylens.transforms import build_transform


def seed_for(seed, epoch, identity, domain):
    value = f'galaxylens-9b-v1:{seed}:{epoch}:{identity}:{domain}'.encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'big')


class EpochSampler(Sampler):
    """Derive shuffle from epoch, and send epoch explicitly with every index."""
    def __init__(self, size, seed, epoch=1):
        self.size, self.seed, self.epoch = size, seed, epoch

    def __len__(self): return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed(seed_for(self.seed, self.epoch, 0, 'shuffle'))
        for index in torch.randperm(self.size, generator=generator).tolist():
            yield self.epoch, index


class SeededImages(Dataset):
    """The wrapped dataset returns PIL image and label; identities are stable IDs."""
    def __init__(self, base, identities, seed, quality):
        if len(base) != len(identities): raise ValueError('Identity count mismatch')
        self.base, self.identities, self.seed = base, list(map(int, identities)), seed
        self.transform = build_transform(training=True, quality_augmentation=quality)

    def __len__(self): return len(self.base)

    def __getitem__(self, key):
        epoch, index = key
        image, label = self.base[index]
        rng = seed_for(self.seed, epoch, self.identities[index], 'augmentation')
        p, n, t = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            random.seed(rng); np.random.seed(rng % (2**32)); torch.random.default_generator.manual_seed(rng)
            image = self.transform(image)
        finally:
            random.setstate(p); np.random.set_state(n); torch.set_rng_state(t)
        return image, label
