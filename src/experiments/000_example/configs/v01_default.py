from dataclasses import dataclass, field
from pathlib import Path

from src.settings import settings
from src.utils.utils import resolve_version

MAJOR_VERSION, MINOR_VERSION = resolve_version(__file__)


@dataclass
class Config:
    # --- Experiment ---
    major_version: str = MAJOR_VERSION
    minor_version: str = MINOR_VERSION
    seed: int = 42
    debug: bool = False

    # --- Paths ---
    work_dir: Path = settings.work_dir
    input_dir: Path = field(default_factory=lambda: settings.input_dir)
    competition_data_dir: Path = field(default_factory=lambda: settings.competition_data_dir)
    output_dir: Path | None = None  # Auto-set in __post_init__

    # --- CV ---
    n_folds: int = 5

    def __post_init__(self) -> None:
        if self.output_dir is None:
            self.output_dir = self.work_dir / "output" / self.major_version / self.minor_version
        self.output_dir.mkdir(parents=True, exist_ok=True)
