import sys
from pathlib import Path

import pytest
import torch
from torchvision.models import EfficientNet_B0_Weights

from galaxylens.labels import CLASS_NAMES
from galaxylens.model import build_efficientnet_b0, load_checkpoint
from scripts import experiment9b_train


def test_efficientnet_synthetic_output_and_checkpoint(tmp_path):
    torch.set_num_threads(2)
    model = build_efficientnet_b0(pretrained=False).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        before = model(x)
    assert before.shape == (1, 10) and torch.isfinite(before).all()
    path = tmp_path / 'model.pt'
    torch.save({'architecture': 'torchvision_efficientnet_b0', 'class_names': list(CLASS_NAMES),
                'model_state_dict': model.state_dict()}, path)
    restored, _ = load_checkpoint(str(path), torch.device('cpu'))
    with torch.inference_mode():
        assert torch.equal(before, restored(x))


def test_pretrained_missing_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr('galaxylens.model.efficientnet_weights_path', lambda: tmp_path / 'missing-7f5810bc.pth')
    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', lambda *a, **kw: pytest.fail('download attempted'))
    with pytest.raises(FileNotFoundError, match='no automatic download'):
        build_efficientnet_b0(pretrained=True)


def test_cached_weights_require_hash(tmp_path, monkeypatch):
    path = tmp_path / 'efficientnet_b0_rwightman-7f5810bc.pth'
    path.write_bytes(b'not pretrained weights')
    monkeypatch.setattr('galaxylens.model.efficientnet_weights_path', lambda: path)
    with pytest.raises(ValueError, match='hash check'):
        build_efficientnet_b0(pretrained=True)


def test_efficientnet_matches_training_settings_and_is_isolated():
    a = experiment9b_train.config_for('torchvision_resnet18', 42, True)
    b = experiment9b_train.config_for('torchvision_efficientnet_b0', 42, True)
    for key in ('seed','quality_augmentation','splits','batch_size','epochs','patience','lr','weight_decay',
                'pretrained','optimizer','mixed_precision','workers','prefetch_factor','pin_memory',
                'augmentation_rng','sampler','normalization','image_size','selection','quality_policy_sha256'):
        assert a[key] == b[key]
    assert b['protocol'] == 'experiment11-v1'
    assert b['initialization'] == 'EfficientNet_B0_Weights.IMAGENET1K_V1'
    assert EfficientNet_B0_Weights.IMAGENET1K_V1.url.startswith('https://download.pytorch.org/')


def test_pilot_plan_is_validation_only_and_separate():
    from scripts import experiment11
    assert experiment11.REPORT.parts[:3] == ('reports','experiments','experiment11')
    assert experiment11.CHECKPOINTS.parts[:3] == ('artifacts','checkpoints','experiment11')
    assert experiment11.ARCH == 'torchvision_efficientnet_b0'


def test_pilot_skips_complete_and_refuses_conflicting_comparison(tmp_path, monkeypatch):
    from scripts import experiment11 as e
    report = tmp_path/'report'; report.mkdir()
    (report/'epoch_01.json').write_text('{"metrics": {"macro_f1": 0.5}}')
    (report/'comparison.json').write_text('{}')
    monkeypatch.setattr(e, 'REPORT', report)
    monkeypatch.setattr(e.train, 'inspect_cell', lambda *args: {'action':'complete','selected':'x.pt','selected_sha256':'abc','best_epoch':1})
    monkeypatch.setattr(e.subprocess, 'run', lambda *a, **k: pytest.fail('completed run must not retrain'))
    with pytest.raises(ValueError, match='conflicts'):
        e.run_pilot({'state': {'action':'complete'}})
