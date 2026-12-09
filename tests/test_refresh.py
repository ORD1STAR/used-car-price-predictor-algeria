import json
from pathlib import Path

import yaml

from carprice.cli import main
from carprice.raw_synth import generate_raw_listings, write_raw
from carprice.refresh import promote_if_better, refresh

ROOT = Path(__file__).resolve().parent.parent


def test_refresh_creates_version_and_promotes_first_model(tmp_path):
    raw = tmp_path / "raw.jsonl"
    write_raw(raw, generate_raw_listings(1200, seed=3))
    result = refresh([raw], tmp_path / "models", tmp_path / "data", version="v1")
    version_dir = tmp_path / "models" / "versions" / "v1"
    for name in ("price_model.joblib", "price_model_listings.parquet", "metrics.json",
                 "cleaning_report.json"):  # fmt: skip
        assert (version_dir / name).exists(), name
    assert result["promoted"] is True
    assert (tmp_path / "models" / "price_model.joblib").exists()
    current = json.loads((tmp_path / "models" / "current.json").read_text(encoding="utf-8"))
    assert current["version"] == "v1"


def test_worse_model_is_not_promoted(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "current.json").write_text(json.dumps({"val_mape": 0.05, "version": "old"}))
    assert promote_if_better(models / "versions" / "new", models, {"val_mape": 0.09}) is False
    assert json.loads((models / "current.json").read_text())["version"] == "old"


def test_refresh_cli(tmp_path):
    raw = tmp_path / "raw.jsonl"
    write_raw(raw, generate_raw_listings(800, seed=4))
    args = ["refresh", str(raw), "--models", str(tmp_path / "m"), "--work", str(tmp_path / "d")]
    assert main(args) == 0
    assert len(list((tmp_path / "m" / "versions").iterdir())) == 1


def test_docker_files_are_consistent():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    api = compose["services"]["api"]
    assert api["build"] == "." and "8000:8000" in api["ports"]
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "carprice" in dockerfile and "EXPOSE 8000" in dockerfile
    assert "refresh" in compose["services"]
