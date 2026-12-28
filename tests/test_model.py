import numpy as np
import torch

from minecd.baselines import Difference, always
from minecd.metrics import f1
from minecd.model import SiameseUNet
from minecd.preprocess import to_input, to_input_torch
from minecd.serve import TILE
from minecd.train import loss_fn


def random_images(n=2, h=TILE, w=TILE, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, h, w, 3), dtype=np.uint8)


def test_training_and_serving_prepare_images_the_same_way():
    x = random_images()
    assert np.allclose(to_input(x), to_input_torch(torch.from_numpy(x)).numpy(), atol=1e-6)


def test_output_is_one_score_per_pixel_and_a_small_batch_can_be_learned():
    torch.manual_seed(0)
    model = SiameseUNet("resnet18", pretrained=False)
    a = torch.randn(4, 3, 64, 64)
    mask = torch.zeros(4, 64, 64, dtype=torch.bool); mask[:, 16:48, 16:48] = True
    b = torch.where(mask[:, None], a + 3, a)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(40):
        out = model(a, b)
        assert out.shape == (4, 1, 64, 64)
        loss = loss_fn(out[:, 0], mask, 1.0)
        opt.zero_grad(); loss.backward(); opt.step()
    said = out[:, 0] > 0
    assert f1((said & mask).sum(), (said & ~mask).sum(), (~said & mask).sum()) > 0.97


def test_baselines_find_an_obvious_change():
    a = np.full((1, 128, 128, 3), 90, np.uint8)
    a += np.random.default_rng(0).integers(0, 20, a.shape, dtype=np.uint8)
    b = a.copy(); b[0, 40:80, 40:80] += 120
    s = Difference(blur=3)(torch.from_numpy(a), torch.from_numpy(b))[0]
    assert s[50:70, 50:70].min() > s[100:, 100:].max()
    assert always(torch.from_numpy(a), None).mean() == 1


def test_onnx_copy_gives_the_same_scores(exported):
    model, detector, _ = exported
    for n in (1, 3):   # any batch size
        a, b = random_images(n, seed=1), random_images(n, seed=2)
        with torch.no_grad():
            ours = torch.sigmoid(model(to_input_torch(torch.from_numpy(a)),
                                       to_input_torch(torch.from_numpy(b))))[:, 0].numpy()
        assert np.abs(ours - detector.tiles(a, b)).max() < 1e-4


def test_large_images_are_stitched_without_gaps(exported):
    _, detector, _ = exported
    a, b = random_images(1, 300, 513, 1)[0], random_images(1, 300, 513, 2)[0]
    s = detector.score(a, b)
    assert s.shape == (300, 513) and np.isfinite(s).all() and 0 <= s.min() and s.max() <= 1
    one = detector.score(a[:TILE, :TILE], b[:TILE, :TILE])
    assert np.allclose(one, detector.tiles(a[None, :TILE, :TILE], b[None, :TILE, :TILE])[0])


def test_training_plans_fewer_epochs_when_time_is_short_and_can_resume(fake_data, tmp_path, capsys):
    from minecd.config import Config
    from minecd.data import MineChange
    from minecd.train import train
    cfg = Config(out_dir=str(tmp_path), encoder="resnet18", pretrained=False, workers=0, batch_size=4,
                 epochs=5, max_train_patches=8, max_eval_patches=4, warmup_steps=1, max_hours=1e-6)
    data = [MineChange(fake_data, s) for s in ("train", "val")]
    changed = np.array([data[0].raw(i)[2].mean() for i in range(len(data[0]))])
    train(cfg, *data, changed, "cpu")
    assert len((tmp_path / "training_log.csv").read_text().splitlines()) == 2   # header and one epoch
    cfg.epochs, cfg.max_hours = 2, 1
    train(cfg, *data, changed, "cpu")
    assert "resuming at epoch 2" in capsys.readouterr().out
    assert len((tmp_path / "training_log.csv").read_text().splitlines()) == 3
