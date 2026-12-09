"""Weekly refresh: (scrape) -> clean -> train -> versioned model, promoted only if not worse.

Layout under the models directory:
    versions/<UTC timestamp>/price_model.joblib, price_model_listings.parquet, metrics.json
    price_model.joblib + price_model_listings.parquet   <- the promoted (served) model
    current.json                                         <- metrics of the promoted model
"""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from carprice.clean import run_cleaning
from carprice.train import REFERENCE_YEAR, listings_path_for, train

MODEL_NAME = "price_model.joblib"


def promote_if_better(version_dir: Path, models_dir: Path, metrics: dict) -> bool:
    """Copy the new version to the served location unless its MAPE is worse."""
    current_file = models_dir / "current.json"
    if current_file.exists():
        current = json.loads(current_file.read_text(encoding="utf-8"))
        if metrics["val_mape"] > current["val_mape"]:
            return False
    model = version_dir / MODEL_NAME
    shutil.copy2(model, models_dir / MODEL_NAME)
    shutil.copy2(listings_path_for(model), listings_path_for(models_dir / MODEL_NAME))
    current_file.write_text(
        json.dumps({**metrics, "version": version_dir.name}, indent=2), encoding="utf-8"
    )
    return True


def refresh(
    raw_paths: list[str | Path],
    models_dir: str | Path = "models",
    work_dir: str | Path = "data",
    version: str | None = None,
) -> dict:
    models_dir, work_dir = Path(models_dir), Path(work_dir)
    version = version or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    version_dir = models_dir / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=False)

    clean_path = work_dir / "clean" / f"listings_{version}.parquet"
    cleaning = run_cleaning(raw_paths, clean_path, version_dir, REFERENCE_YEAR)
    metrics = train(clean_path, version_dir / MODEL_NAME)
    (version_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    promoted = promote_if_better(version_dir, models_dir, metrics)
    return {
        "version": version,
        "clean_rows": cleaning["output_rows"],
        "metrics": metrics,
        "promoted": promoted,
    }
