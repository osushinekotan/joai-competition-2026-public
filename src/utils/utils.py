from pathlib import Path


def resolve_version(config_file: str) -> tuple[str, str]:
    """Resolve major_version and minor_version from a config file path.

    major_version: name of the experiment directory (parent of configs/)
    minor_version: stem of the config file (e.g. "v01")

    Usage:
        major_version, minor_version = resolve_version(__file__)
    """
    p = Path(config_file).resolve()
    minor_version = p.stem  # e.g. "v01"
    major_version = p.parent.parent.name  # configs -> experiment dir
    return major_version, minor_version
