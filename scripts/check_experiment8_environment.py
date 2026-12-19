"""Fast, read-only preflight for the independent Experiment 8 runner."""
import torch
import torchvision

if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable')
if str(torch.__version__) != '2.11.0+cu128' or str(torchvision.__version__) != '0.26.0+cu128':
    raise RuntimeError(f'Unexpected environment: torch={torch.__version__}, torchvision={torchvision.__version__}')
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, 'torchvision:', torchvision.__version__, flush=True)
