from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_work_dir() -> Path:
    mnt = Path("/mnt/work")
    if mnt.exists():
        return mnt
    return Path("data/work")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    competition_name: str = Field(default="", alias="KAGGLE_COMPETITION_NAME")
    work_dir: Path = _resolve_work_dir()
    input_dir: Path | None = None
    competition_data_dir: Path | None = None

    def model_post_init(self, _context: object) -> None:
        if self.input_dir is None:
            self.input_dir = self.work_dir / "input"
        if self.competition_data_dir is None:
            self.competition_data_dir = self.input_dir / self.competition_name


settings = Settings()
