#!/usr/bin/env python
"""Evaluate SRF region-zeroing interventions on the frozen validation split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from galaxylens.data import Galaxy10H5Dataset
from galaxylens.labels import CLASS_NAMES
from galaxylens.metrics import summarize_predictions
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
    split = json.loads(Path('data/splits/split_seed42.json').read_text(encoding='utf-8'))
    ds = Galaxy10H5Dataset('data/raw/Galaxy10_DECals.h5', split['indices']['validation'], build_transform(training=False))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model, checkpoint = load_checkpoint(args.checkpoint, torch.device('cuda'))
    if checkpoint['architecture'] != 'spatial_region_resnet18': raise ValueError('Expected SRF checkpoint')
    torch.set_num_threads(4)
    def predict(regions):
        truth, predictions = [], []
        with torch.inference_mode():
            for images, labels in loader:
                logits = model(images.cuda(), ablate_regions=regions)
                truth.extend(labels.tolist()); predictions.extend(logits.argmax(1).cpu().tolist())
        return np.asarray(truth), np.asarray(predictions)
    y, clean = predict(())
    base = summarize_predictions(y, clean, CLASS_NAMES)
    conditions = {}
    for name, regions in [('central',(0,)), ('inner',(1,)), ('outer',(2,)), ('all',(0,1,2))]:
        yy, predictions = predict(regions)
        if not np.array_equal(y, yy): raise RuntimeError('Validation order changed')
        metrics = summarize_predictions(y, predictions, CLASS_NAMES)
        transitions = np.zeros((10,10), dtype=np.int64)
        np.add.at(transitions, (clean, predictions), 1)
        conditions[name] = {'metrics': metrics, 'prediction_changes': int((clean != predictions).sum()),
                            'prediction_transition_matrix': transitions.tolist(),
                            'accuracy_change': metrics['accuracy']-base['accuracy'],
                            'macro_f1_change': metrics['macro_f1']-base['macro_f1']}
    with open(args.checkpoint,'rb') as f: sha = hashlib.file_digest(f,'sha256').hexdigest()
    result = {'split':'validation','checkpoint':args.checkpoint,'checkpoint_sha256':sha,
              'seed':checkpoint['training_config']['seed'],'clean_metrics':base,'conditions':conditions,
              'interpretation':'Zeroing features can introduce distribution shift and does not establish causation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    print('Saved validation ablation:',out,flush=True)


if __name__ == '__main__': main()
