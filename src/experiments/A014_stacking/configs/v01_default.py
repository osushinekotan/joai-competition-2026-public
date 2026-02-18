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

    work_dir: Path = settings.work_dir
    input_dir: Path = field(default_factory=lambda: settings.input_dir)
    competition_data_dir: Path = field(default_factory=lambda: settings.competition_data_dir)
    output_dir: Path | None = None

    n_folds: int = 10
    train_folds: list[int] | None = None
    group_col: str = "sample_id"

    # base model の (major_version, minor_version) リスト
    base_models: list[tuple[str, str]] = field(
        default_factory=lambda: [
            ("A013_acceleration", "v01_default"),
            ("A013_acceleration", "v02"),
            ("A013_acceleration", "v03"),
            ("A013_acceleration", "v04"),
            ("A013_acceleration", "v05"),
        ]
    )

    # Ridge パラメータ
    ridge_alpha: float = 100.0

    def __post_init__(self) -> None:
        if self.train_folds is None:
            self.train_folds = list(range(self.n_folds))
        if self.output_dir is None:
            self.output_dir = self.work_dir / "output" / self.major_version / self.minor_version
        self.output_dir.mkdir(parents=True, exist_ok=True)
