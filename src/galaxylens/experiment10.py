"""Pure test-time view and probability-fusion helpers for Experiment 10."""
from __future__ import annotations

import time
import numpy as np
import torch

MODES = {'identity': 1, 'rotations4': 4, 'dihedral8': 8}


def views(batch: torch.Tensor, mode: str):
    """Identity, quarter turns, and (for D4) reflected quarter turns, without interpolation."""
    if mode not in MODES: raise ValueError(f'Unsupported view mode: {mode}')
    if batch.ndim != 4 or batch.shape[-2] != batch.shape[-1]:
        raise ValueError('Expected square NCHW images')
    yield batch
    if mode == 'identity': return
    for k in (1, 2, 3): yield torch.rot90(batch, k, dims=(-2, -1))
    if mode == 'dihedral8':
        flipped = torch.flip(batch, dims=(-1,))
        for k in (0, 1, 2, 3): yield torch.rot90(flipped, k, dims=(-2, -1))


def average_probabilities(probabilities):
    values = [np.asarray(x, dtype=np.float64) for x in probabilities]
    if not values or any(x.shape != values[0].shape for x in values): raise ValueError('Probability shapes mismatch')
    if values[0].ndim != 2 or values[0].shape[1] != 10: raise ValueError('Expected N×10 probabilities')
    if any(not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x.sum(axis=1), 1, atol=1e-6) for x in values):
        raise ValueError('Invalid probabilities')
    return np.mean(np.stack(values, axis=0), axis=0)


def infer_probabilities(model, loader, device, mode):
    """Measured standalone pass: views are averaged as softmax probabilities per image."""
    model.eval(); ys=[]; batches=[]; start=time.perf_counter()
    if device.type == 'cuda': torch.cuda.synchronize(device)
    with torch.inference_mode():
        for images, labels in loader:
            images=images.to(device, non_blocking=device.type == 'cuda')
            probabilities=[]
            for transformed in views(images, mode):
                logits=model(transformed)
                if logits.ndim != 2 or logits.shape[1] != 10: raise ValueError('Expected ten class logits')
                probabilities.append(logits.softmax(dim=1).to(torch.float64))
            batches.append(torch.stack(probabilities).mean(dim=0).cpu().numpy())
            ys.extend(labels.tolist())
    if device.type == 'cuda': torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-start
    if not batches: raise ValueError('Empty validation loader')
    return np.concatenate(batches,axis=0), np.asarray(ys,dtype=np.int64), elapsed
