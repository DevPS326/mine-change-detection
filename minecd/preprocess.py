"""Turn image pairs into model input.

Training (PyTorch) and serving (NumPy + ONNX) must do exactly the same thing here,
so both read these constants and tests/test_parity.py compares the two versions.
"""
import numpy as np

MEAN = (0.485, 0.456, 0.406)   # ImageNet, because the encoder was trained on ImageNet
STD = (0.229, 0.224, 0.225)


def to_input(rgb_u8):
    """NumPy: uint8 [N,H,W,3] to float32 [N,3,H,W]."""
    x = rgb_u8.astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(0, 3, 1, 2)


def to_input_torch(rgb_u8, jitter=None):
    """Torch: uint8 [N,H,W,3] to float32 [N,3,H,W]. jitter is used in training only."""
    import torch
    x = rgb_u8.float() / 255.0
    if jitter:
        n = x.shape[0]
        gain = 1 + (torch.rand(n, 1, 1, 3, device=x.device) * 2 - 1) * jitter
        shift = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * jitter / 2
        x = (x * gain + shift).clamp(0, 1)
    mean = torch.tensor(MEAN, device=x.device)
    std = torch.tensor(STD, device=x.device)
    return ((x - mean) / std).permute(0, 3, 1, 2).contiguous()
