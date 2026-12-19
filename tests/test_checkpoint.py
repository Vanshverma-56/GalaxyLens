import pytest
import torch
from pathlib import Path
import pickle

from galaxylens.labels import CLASS_NAMES
from galaxylens.model import ARCHITECTURES, evaluation_output_path, load_checkpoint


class UnsupportedMetadata:
    pass


def test_restricted_legacy_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "legacy.pt"
    model = ARCHITECTURES["torchvision_resnet18"](pretrained=False)
    torch.save({"class_names": list(CLASS_NAMES), "model_state_dict": model.state_dict(),
                "environment": {"torch": torch.torch_version.TorchVersion("2.11.0")}}, path)
    original_load = torch.load
    calls = []
    def recording_load(*args, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return original_load(*args, **kwargs)
    monkeypatch.setattr(torch, "load", recording_load)
    with pytest.warns(UserWarning, match="legacy baseline"):
        _, checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert calls == [True]
    assert str(checkpoint["environment"]["torch"]) == "2.11.0"


def test_reject_unsupported_serialized_object(tmp_path):
    path = tmp_path / "untrusted.pt"
    torch.save({"unexpected": UnsupportedMetadata()}, path)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_checkpoint_round_trip(tmp_path, architecture):
    torch.manual_seed(42)
    model = ARCHITECTURES[architecture](pretrained=False).eval()
    inputs = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = model(inputs)
    path = tmp_path / "model.pt"
    torch.save({"architecture": architecture, "class_names": list(CLASS_NAMES),
                "model_state_dict": model.state_dict()}, path)
    loaded, metadata = load_checkpoint(path, torch.device("cpu"))
    with torch.no_grad():
        torch.testing.assert_close(loaded(inputs), expected, rtol=0, atol=0)
    assert metadata["architecture"] == architecture
    assert not loaded.training


def test_legacy_baseline_and_invalid_metadata(tmp_path):
    model = ARCHITECTURES["torchvision_resnet18"](pretrained=False)
    checkpoint = {"class_names": list(CLASS_NAMES), "model_state_dict": model.state_dict()}
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    with pytest.warns(UserWarning, match="legacy baseline"):
        load_checkpoint(path, torch.device("cpu"))
    checkpoint["architecture"] = "unknown"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Unsupported checkpoint architecture"):
        load_checkpoint(path, torch.device("cpu"))
    checkpoint["architecture"] = "torchvision_resnet18"
    checkpoint["class_names"] = list(reversed(CLASS_NAMES))
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="class ordering"):
        load_checkpoint(path, torch.device("cpu"))
    del checkpoint["class_names"]
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="class ordering"):
        load_checkpoint(path, torch.device("cpu"))
    checkpoint["class_names"] = list(CLASS_NAMES)
    checkpoint["architecture"] = "multiscale_resnet18"
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path, torch.device("cpu"))
    checkpoint["architecture"] = "torchvision_resnet18"
    del checkpoint["model_state_dict"]["fc.weight"]
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match="fc.weight"):
        load_checkpoint(path, torch.device("cpu"))


def test_report_paths_protect_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = {"architecture": "multiscale_resnet18"}
    assert Path(evaluation_output_path(checkpoint, None, "test_metrics.json")) == Path(
        "reports/experiments/multiscale_resnet18/test_metrics.json"
    )
    with pytest.raises(ValueError, match="cannot write"):
        evaluation_output_path(checkpoint, "reports/baseline/test_metrics.json", "test_metrics.json")
