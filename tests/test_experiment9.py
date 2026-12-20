import random

import numpy as np
import pytest
import torch
from PIL import Image

from galaxylens.transforms import QualityAugment, build_transform
from scripts import experiment8b, experiment9, experiment9_generalization


def test_quality_augmentation_is_training_only():
    assert any(isinstance(op, QualityAugment) for op in build_transform(training=True, quality_augmentation=True).transforms)
    assert not any(isinstance(op, QualityAugment) for op in build_transform(training=False, quality_augmentation=True).transforms)


def test_quality_augmentation_reproducible_with_saved_rngs():
    image = Image.fromarray(np.arange(48*48*3, dtype=np.uint8).reshape(48, 48, 3))
    def sample():
        random.seed(43); np.random.seed(43); torch.manual_seed(43)
        return build_transform(training=True, quality_augmentation=True)(image)
    assert torch.equal(sample(), sample())


def test_factorial_effects_and_paired_interaction():
    cells = {str(s): {'baseline': {'off': 0.70, 'on': 0.74},
                      'spatial_region': {'off': 0.72, 'on': 0.78}} for s in (42, 43, 44)}
    result = experiment9.factorial(cells)
    assert result['augmentation']['mean'] == pytest.approx(.05)
    assert result['architecture']['mean'] == pytest.approx(.03)
    assert result['interaction']['mean'] == pytest.approx(.02)
    assert result['interaction']['sample_stddev'] == pytest.approx(0)


def test_generalization_restricts_prespecified_conditions():
    image = Image.new('RGB', (16, 16), (120, 80, 40))
    assert experiment9_generalization.perturb(image, 'jpeg_quality', 20).size == image.size
    assert experiment9_generalization.perturb(image, 'gamma', 0.6).size == image.size
    with pytest.raises(ValueError): experiment9_generalization.perturb(image, 'jpeg_quality', 30)


def test_augmented_run_requires_explicit_quality_flag(tmp_path, monkeypatch):
    report, ckpt = tmp_path/'reports', tmp_path/'checkpoints'
    report.mkdir(); ckpt.mkdir()
    import json
    (report/'summary.json').write_text(json.dumps({'history': [], 'completed_epochs': 0}))
    config={'architecture':'torchvision_resnet18','seed':43,'splits':'data/splits/split_seed42.json',
            'data':'data/raw/Galaxy10_DECals.h5','batch_size':32,'epochs':12,'patience':4,
            'lr':0.0003,'weight_decay':0.0001,'pretrained':True,'optimizer':'AdamW',
            'mixed_precision':False,'workers':0,'image_size':224,
            'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},
            'augmentation':'random horizontal and vertical flips','selection':'validation macro F1'}
    (report/'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='quality_augmentation'):
        experiment8b.inspect_run(43, 'baseline', report_paths=(report,ckpt), quality_augmentation=True)


def test_generalization_rejects_test_split(tmp_path):
    p = tmp_path/'result.json'; p.write_text('{"split": "test"}')
    with pytest.raises(ValueError, match='metadata'):
        experiment9.generalization_valid(p, {'selected_sha256':'abc','selected':'model.pt'})


def test_configuration_rejects_mismatched_protocol():
    config={'benchmark':False,'pretrained':True,'optimizer':'AdamW','mixed_precision':False,
            'workers':0,'python':'3.11.9','torch':'2.11.0+cu128','torchvision':'0.26.0+cu128',
            'quality_augmentation':True,'quality_policy_sha256':experiment9.QUALITY_POLICY_SHA256}
    experiment9.validate_config(config, augmented=True)
    config['mixed_precision']=True
    with pytest.raises(ValueError,match='mixed_precision'): experiment9.validate_config(config, augmented=True)


def test_augmented_checkpoint_resume_and_skip(tmp_path):
    import hashlib
    import json
    report, ckpt = tmp_path/'reports', tmp_path/'checkpoints'
    report.mkdir(); ckpt.mkdir()
    config={'architecture':'torchvision_resnet18','seed':43,'splits':'data/splits/split_seed42.json',
            'data':'data/raw/Galaxy10_DECals.h5','batch_size':32,'epochs':12,'patience':4,
            'lr':0.0003,'weight_decay':0.0001,'pretrained':True,'optimizer':'AdamW',
            'mixed_precision':False,'workers':0,'image_size':224,'quality_augmentation':True,
            'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},
            'augmentation':'random horizontal and vertical flips','selection':'validation macro F1'}
    (report/'config.json').write_text(json.dumps(config))
    history=[]
    for epoch in range(1,6):
        path=ckpt/f'epoch_{epoch:02}.pt'; payload=f'checkpoint {epoch}'.encode(); path.write_bytes(payload)
        row={'epoch':epoch,'macro_f1':0.8 if epoch==1 else 0.7}; history.append(row)
        record={'row':row,'checkpoint':str(path),'sha256':hashlib.sha256(payload).hexdigest()}
        (report/f'epoch_{epoch:02}.json').write_text(json.dumps(record))
        (report/'summary.json').write_text(json.dumps({'history':history,'completed_epochs':epoch,
            'best_validation_macro_f1':0.8,'best_checkpoint':str(ckpt/'epoch_01.pt')}))
        plan=experiment8b.inspect_run(43,'baseline',report_paths=(report,ckpt),quality_augmentation=True)
        assert plan['action'] == ('complete' if epoch==5 else 'resume')
    (ckpt/'epoch_05.pt').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='mismatch'):
        experiment8b.inspect_run(43,'baseline',report_paths=(report,ckpt),quality_augmentation=True)
