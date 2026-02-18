"""Scan all experiments' README.md front matter and generate src/experiments/index.yaml."""

from pathlib import Path

import tyro
import yaml


def _parse_front_matter(readme: Path) -> dict | None:
    """Extract YAML front matter from a README.md file."""
    text = readme.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return None
    end = text.find("---", 3)
    if end == -1:
        return None
    fm = yaml.safe_load(text[3:end])
    return fm if isinstance(fm, dict) else None


def main(
    experiments_dir: Path = Path("src/experiments"),
    output: Path | None = None,
) -> None:
    """Collect front matter from all experiments' README.md and write index.yaml.

    Args:
        experiments_dir: Root directory containing experiment subdirectories.
        output: Output YAML path. Defaults to <experiments_dir>/index.yaml.
    """
    if output is None:
        output = experiments_dir / "index.yaml"

    entries: list[dict] = []
    for readme in sorted(experiments_dir.glob("*/README.md")):
        fm = _parse_front_matter(readme)
        if fm is not None:
            entries.append(fm)

    output.write_text(
        yaml.dump(entries, allow_unicode=True, default_flow_style=False, sort_keys=False), encoding="utf-8"
    )
    print(f"Wrote {len(entries)} entries to {output}")


if __name__ == "__main__":
    tyro.cli(main)
