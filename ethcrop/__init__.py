"""ETH-CropPlots: crop-type classification of Ethiopian highland plots from satellite embeddings."""
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_ENV = re.compile(r"\$\{(\w+):-([^}]*)\}")


def load_config(path=None):
    """config.yaml with ${VAR:-default} expanded from the environment."""
    text = Path(path or ROOT / "config.yaml").read_text()
    return yaml.safe_load(_ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2)), text))


def data_dir(cfg, *parts):
    """A path under the output data root; directories are created 750."""
    p = Path(cfg["paths"]["data"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(p.parent, 0o750)
    return p


def write_protected(df, path):
    """Parquet with file mode 640 (plot locations and labels are partner data)."""
    df.to_parquet(path, index=False)
    os.chmod(path, 0o640)
