"""Every setting of a run in one place. It is saved as JSON beside the results."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path


@dataclass
class Config:
    # data
    data_dir: str = "data/minenetcd256"
    out_dir: str = "runs/first"
    image_size: int = 256
    metres_per_pixel: float = 1.2      # ground size of one pixel in MineNetCD

    # model
    encoder: str = "resnet34"          # resnet18 is the faster choice
    pretrained: bool = True            # start from ImageNet weights

    # training
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    blank_per_change: float = 1.0      # unchanged patches drawn for each changed one
    colour_jitter: float = 0.2         # drawn separately for each date
    dice_weight: float = 1.0
    max_hours: float = 6.0             # stop cleanly before a Kaggle session ends
    workers: int = 4
    seed: int = 8888

    # limits used only by the quick check (0 means no limit)
    max_train_patches: int = 0
    max_eval_patches: int = 0

    # evaluation
    bootstrap_rounds: int = 2000
    study_errors_on: str = "val"       # "test" only for the final version, when nothing is left to choose

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path):
        return Config(**json.loads(Path(path).read_text()))

    def quick(self, **kw):
        """A small copy of this run that proves every step works. Its scores mean nothing."""
        small = dict(epochs=1, max_train_patches=256, max_eval_patches=400,
                     bootstrap_rounds=200, warmup_steps=5)
        return replace(self, **{**small, **kw})
