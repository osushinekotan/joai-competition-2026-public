import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import tyro
from kaggle import KaggleApi
from loguru import logger

from src.settings import settings


@dataclass
class Args:
    """コンペティション・データセットのダウンロード"""

    competition: str = settings.competition_name
    datasets: list[str] = field(default_factory=list)  # (e.g. "username/dataset-name")
    force: bool = False


def competition_download(
    client: KaggleApi,
    competition: str,
    output_dir: Path,
    force: bool = False,
) -> None:
    """コンペティションデータをダウンロードして解凍する"""
    zipfile_path = output_dir / f"{competition}.zip"
    output_dir.mkdir(exist_ok=True, parents=True)

    if not zipfile_path.is_file() or force:
        logger.info(f"Downloading competition: {competition}")
        client.competition_download_files(
            competition=competition,
            path=output_dir,
            quiet=False,
            force=force,
        )
        subprocess.run(
            ["unzip", "-o", "-q", str(zipfile_path), "-d", str(output_dir)],
            check=True,
        )
    else:
        logger.info(f"Competition data ({competition}) already exists.")


def datasets_download(
    client: KaggleApi,
    handles: list[str],
    destination: Path,
    force: bool = False,
) -> None:
    """Kaggle データセットをダウンロードして解凍する"""
    for dataset in handles:
        dataset_name = dataset.split("/")[1]
        out_dir = destination / dataset_name
        zipfile_path = out_dir / f"{dataset_name}.zip"
        out_dir.mkdir(exist_ok=True, parents=True)

        if not zipfile_path.is_file() or force:
            logger.info(f"Downloading dataset: {dataset}")
            client.dataset_download_files(
                dataset=dataset,
                quiet=False,
                unzip=False,
                path=out_dir,
                force=force,
            )
            subprocess.run(
                ["unzip", "-o", "-q", str(zipfile_path), "-d", str(out_dir)],
                check=True,
            )
        else:
            logger.info(f"Dataset ({dataset}) already exists.")


def main(args: Args) -> None:
    client = KaggleApi()
    client.authenticate()

    # コンペティションデータのダウンロード
    if args.competition:
        competition_download(
            client=client,
            competition=args.competition,
            output_dir=settings.competition_data_dir,
            force=args.force,
        )

    # 追加データセットのダウンロード
    if args.datasets:
        datasets_download(
            client=client,
            handles=args.datasets,
            destination=settings.input_dir,
            force=args.force,
        )


if __name__ == "__main__":
    main(tyro.cli(Args))
