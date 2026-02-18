from dataclasses import dataclass, field
from pathlib import Path

from src.settings import settings
from src.utils.utils import resolve_version

MAJOR_VERSION, MINOR_VERSION = resolve_version(__file__)


@dataclass
class Config:
    major_version: str = MAJOR_VERSION
    minor_version: str = MINOR_VERSION
    seed: int = 42
    debug: bool = False
    overwrite: bool = False

    work_dir: Path = settings.work_dir
    input_dir: Path = field(default_factory=lambda: settings.input_dir)
    competition_data_dir: Path = field(default_factory=lambda: settings.competition_data_dir)
    output_dir: Path | None = None

    n_folds: int = 5
    train_folds: list[int] | None = None  # field(default_factory=lambda: [4])

    group_col: str = "sample_id"

    # Temporal shift features (None で無効化)
    shift_offsets: list[int] | None = field(default_factory=lambda: [-1, 1, -2, 2, 3, -3])
    diff_offsets: list[int] | None = field(default_factory=lambda: [-1, 1, -2, 2, 3, -3])
    accel_offsets: list[int] | None = field(default_factory=lambda: [-1, 1, -2, 2])
    rolling_mean_windows: list[int] | None = field(default_factory=lambda: [-1, 1, -2, 2, -3, 3, -5, 5, -10, 10])
    rolling_std_windows: list[int] | None = None
    rolling_min_windows: list[int] | None = None
    rolling_max_windows: list[int] | None = None
    rolling_median_windows: list[int] | None = None

    # CutMix augmentation
    cutmix_enabled: bool = True
    cutmix_prob: float = 0.5
    cutmix_alpha: float = 0.1
    cutmix_day_window: int = 10

    # Jittering augmentation
    jittering_enabled: bool = True
    jittering_prob: float = 0.5
    jittering_sigma: float = 0.1

    # Cutout augmentation
    cutout_enabled: bool = False
    cutout_prob: float = 0.5
    cutout_max_ratio: float = 0.2

    # Temporal path (CNN + BiLSTM)
    hidden_channels: int = 64
    num_cnn_layers: int = 1
    kernel_size: int = 1
    hidden_size: int = 1024
    num_lstm_layers: int = 1

    # Static path (Embeddings + MLP)
    mouse_embed_dim: int = 64
    mouse_day_embed_dim: int = 128
    static_hidden_dim: int = 512
    static_dropout: float = 0.5

    # Fusion
    fusion_mode: str = "lstm"

    dropout: float = 0.5

    epochs: int = 40
    batch_size: int = 128
    lr: float = 0.0025
    weight_decay: float = 0.01
    warmup_steps: int = 0
    num_workers: int = 4

    def __post_init__(self) -> None:
        if self.train_folds is None:
            self.train_folds = list(range(self.n_folds))
        if self.output_dir is None:
            self.output_dir = self.work_dir / "output" / self.major_version / self.minor_version
        self.output_dir.mkdir(parents=True, exist_ok=True)
