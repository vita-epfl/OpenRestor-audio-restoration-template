"""Read one benchmark profile for training preparation and submission."""

from pathlib import Path
import tomllib

FIELDS = {"track", "degradation_class", "dataset_root", "checkpoint", "live_manifest", "output_root"}


def load_run_config(path: str | Path) -> dict:
    """Resolve profile paths relative to the TOML file."""
    path = Path(path).resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    unknown = config.keys() - FIELDS
    if unknown:
        raise ValueError(f"Unknown benchmark setting: {sorted(unknown)[0]}")
    if not all(isinstance(value, str) and value.strip() for value in config.values()):
        raise ValueError("Benchmark settings must be nonempty strings.")
    if not {"track", "dataset_root"} <= config.keys():
        raise ValueError("The benchmark profile requires track and dataset_root.")
    for key in ("dataset_root", "checkpoint", "live_manifest", "output_root"):
        if key in config:
            config[key] = (path.parent / config[key]).resolve()
    return config
