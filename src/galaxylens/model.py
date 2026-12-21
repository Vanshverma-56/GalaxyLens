"""Model creation and checkpoint loading."""
from __future__ import annotations
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights, efficientnet_b0, EfficientNet_B0_Weights
from .labels import NUM_CLASSES
from .labels import CLASS_NAMES
from .multiscale_model import build_multiscale_model
from .attention_model import build_attention_model
from .residual_multiscale_model import build_residual_multiscale_model
from .spatial_region_model import build_spatial_region_model, build_global_control_model
from pathlib import Path
import warnings
import hashlib


def efficientnet_weights_path():
    """Official torchvision cache path; this function never downloads weights."""
    name = EfficientNet_B0_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
    return Path(torch.hub.get_dir()) / 'checkpoints' / name


def build_efficientnet_b0(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    model = efficientnet_b0(weights=None)
    if pretrained:
        path = efficientnet_weights_path()
        if not path.is_file():
            raise FileNotFoundError(f'Official EfficientNet-B0 weights are not cached: {path}; no automatic download is performed')
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        expected_prefix = path.stem.rsplit('-', 1)[-1]
        if not digest.startswith(expected_prefix):
            raise ValueError(f'EfficientNet-B0 cached weights failed official filename hash check: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


ARCHITECTURES = {
    "torchvision_resnet18": build_model,
    "multiscale_resnet18": build_multiscale_model,
    "attention_fusion_resnet18": build_attention_model,
    "residual_multiscale_resnet18": build_residual_multiscale_model,
    "spatial_region_resnet18": build_spatial_region_model,
    "global_control_resnet18": build_global_control_model,
    "torchvision_efficientnet_b0": build_efficientnet_b0,
}


def checkpoint_architecture(checkpoint):
    if "architecture" not in checkpoint:
        warnings.warn("Checkpoint has no architecture metadata; assuming legacy baseline ResNet-18.", UserWarning)
        return "torchvision_resnet18"
    architecture = checkpoint["architecture"]
    if not isinstance(architecture, str) or architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported checkpoint architecture: {architecture!r}; supported: {', '.join(ARCHITECTURES)}")
    return architecture


def evaluation_output_path(checkpoint, requested, filename):
    """Choose a report path and protect baseline reports from other architectures."""
    architecture = checkpoint_architecture(checkpoint)
    baseline_dir = Path("reports/baseline").resolve()
    if requested is None:
        directory = baseline_dir if architecture == "torchvision_resnet18" else Path("reports/experiments") / architecture
        return str(directory / filename)
    output = Path(requested)
    if architecture != "torchvision_resnet18" and output.resolve().is_relative_to(baseline_dir):
        raise ValueError("Alternative architectures cannot write reports inside reports/baseline.")
    return str(output)


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this runtime.")
    return torch.device(requested)


def load_checkpoint(path: str, device: torch.device):
    # Older training runs serialized torch.__version__ as TorchVersion.
    # Restrict the allowlist to this known metadata type; never retry unsafely.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary containing metadata and model weights.")
    architecture = checkpoint_architecture(checkpoint)
    names = checkpoint.get("class_names")
    if not isinstance(names, (list, tuple)) or tuple(names) != CLASS_NAMES:
        raise ValueError("Checkpoint class_names must match the canonical Galaxy10 class ordering exactly.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict.")
    model = ARCHITECTURES[architecture](num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint
