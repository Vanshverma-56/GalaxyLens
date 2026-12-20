"""Worker-independent epoch/sample seeding for Experiment 9B."""
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from galaxylens.transforms import build_transform


def seed_for(seed, epoch, identity, domain):
    value = f'galaxylens-9b-v1:{seed}:{epoch}:{identity}:{domain}'.encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'big')


class IndexedCacheImages(Dataset):
    """Read only explicitly supplied image and label indices from cached arrays."""
    def __init__(self, indices, transform=None, images='data/cache/galaxy10_images.npy', labels='data/cache/galaxy10_labels.npy'):
        self.indices=list(map(int,indices));self.transform=transform
        self.images_path=str(images);self.labels_path=str(labels);self.images=None;self.labels=None
        if not Path(images).is_file() or not Path(labels).is_file():raise FileNotFoundError('Missing NumPy cache')

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        if self.images is None:
            self.images=np.load(self.images_path,mmap_mode='r',allow_pickle=False)
            self.labels=np.load(self.labels_path,mmap_mode='r',allow_pickle=False)
            if self.images.dtype!=np.uint8 or self.labels.dtype!=np.uint8 or len(self.images)!=len(self.labels):
                raise ValueError('Invalid image or label cache')
        identity=self.indices[index]
        if identity<0 or identity>=len(self.images):raise IndexError(identity)
        image=Image.fromarray(np.asarray(self.images[identity])).convert('RGB')
        label=int(self.labels[identity])
        if not 0<=label<10:raise ValueError('Invalid class label')
        return (self.transform(image) if self.transform else image),label

    def __getstate__(self):
        state=self.__dict__.copy();state['images']=None;state['labels']=None;return state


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
