import pytest
import torch
from pathlib import Path
import galaxylens.spatial_region_model as spatial

from galaxylens.spatial_region_model import (
    build_global_control_model, build_spatial_region_model, pool_regions, region_masks,
)
from galaxylens.model import evaluation_output_path


@pytest.mark.parametrize('shape', [(1, 1), (2, 2), (3, 5), (7, 7), (4, 9)])
def test_masks_partition_all_cells(shape):
    masks = region_masks(*shape)
    assert masks.shape == (3, *shape)
    assert torch.all(masks.sum(0) == 1)


def test_empty_mask_pools_zero():
    x = torch.ones(2, 3, 2, 2)
    masks = region_masks(2, 2)
    pooled = pool_regions(x)
    assert torch.isfinite(pooled).all()
    assert torch.all(pooled[:, ~masks.flatten(1).any(1), :] == 0)


def test_region_gradients_and_forward_backward():
    torch.manual_seed(1)
    features = torch.randn(2, 4, 7, 9, requires_grad=True)
    pool_regions(features).sum().backward()
    assert torch.all(features.grad != 0)
    model = build_spatial_region_model(pretrained=False).eval()
    x = torch.randn(2, 3, 192, 224)
    output = model(x)
    assert output.shape == (2, 10) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(model.classifier[0].weight.grad).all()
    for i in range(1, 4):
        assert model.projections[i][0].weight.grad.abs().sum() > 0


def test_control_parameter_match_and_finite(monkeypatch):
    a = build_spatial_region_model(pretrained=False).eval()
    b = build_global_control_model(pretrained=False).eval()
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    assert {k: v.shape for k, v in a.state_dict().items()} == {k: v.shape for k, v in b.state_dict().items()}
    def reject_region_pooling(_):
        raise AssertionError('Global control must not compute region features')
    monkeypatch.setattr(spatial, 'pool_regions', reject_region_pooling)
    out = b(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 10) and torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(b.classifier[0].weight.grad).all()


@pytest.mark.parametrize('architecture', ['global_control_resnet18', 'spatial_region_resnet18'])
def test_evaluation_report_isolation(architecture, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = {'architecture': architecture}
    for filename in ('test_metrics.json', 'robustness_metrics.json', 'selective_metrics.json'):
        assert Path(evaluation_output_path(checkpoint, None, filename)) == Path('reports/experiments') / architecture / filename
        with pytest.raises(ValueError, match='cannot write'):
            evaluation_output_path(checkpoint, 'reports/baseline/' + filename, filename)
