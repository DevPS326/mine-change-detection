import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory):
    from make_synthetic import make
    folder = tmp_path_factory.mktemp("fake")
    make(folder)
    return folder


@pytest.fixture(scope="session")
def exported(tmp_path_factory):
    """A small untrained network and its ONNX copy."""
    import torch
    from minecd.model import SiameseUNet
    from minecd.serve import Detector, export
    torch.manual_seed(0)
    model = SiameseUNet("resnet18", pretrained=False).eval()
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    export(model, 0.5, path, 1.2)
    return model, Detector(path), path
