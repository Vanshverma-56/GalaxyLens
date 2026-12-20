"""Prespecified validation-only JPEG and gamma stress tests for Experiment 9."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from galaxylens.labels import CLASS_NAMES
from galaxylens.metrics import summarize_predictions
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform

CONDITIONS = (('jpeg_quality', 20), ('gamma', 0.6))


def perturb(image, kind, value):
    if kind == 'jpeg_quality' and value == 20:
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=20, subsampling=0, optimize=False, progressive=False)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert('RGB').copy()
    if kind == 'gamma' and value == 0.6:
        return image.point([round(255 * (i / 255) ** value) for i in range(256)] * 3)
    raise ValueError('Unrecognized prespecified condition')


class ValidationCorruption(Dataset):
    def __init__(self, kind, value):
        split = json.loads(Path('data/splits/split_seed42.json').read_text(encoding='utf-8'))
        self.indices = split['indices']['validation']
        self.images = np.load('data/cache/galaxy10_images.npy', mmap_mode='r', allow_pickle=False)
        self.labels = np.load('data/cache/galaxy10_labels.npy', mmap_mode='r', allow_pickle=False)
        self.kind, self.value, self.transform = kind, value, build_transform(training=False)

    def __len__(self): return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        image = Image.fromarray(np.array(self.images[i], copy=True)).convert('RGB')
        return self.transform(perturb(image, self.kind, self.value)), int(self.labels[i])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists(): raise FileExistsError(out)
    model, _ = load_checkpoint(args.checkpoint, torch.device('cuda'))
    rows = []
    for kind, value in CONDITIONS:
        loader = DataLoader(ValidationCorruption(kind, value), batch_size=32, shuffle=False, num_workers=0)
        y, predicted = [], []
        with torch.no_grad():
            for x, labels in loader:
                y.extend(labels.tolist()); predicted.extend(model(x.cuda()).argmax(1).cpu().tolist())
        metrics = summarize_predictions(y, predicted, CLASS_NAMES)
        rows.append({'condition': kind, 'value': value, 'n_samples': len(y), **metrics})
    with Path(args.checkpoint).open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
    result = {'split': 'validation', 'checkpoint': args.checkpoint, 'checkpoint_sha256': digest,
              'conditions': rows, 'note': 'Held-out synthetic transformations; not external validation.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2)


if __name__ == '__main__': main()
