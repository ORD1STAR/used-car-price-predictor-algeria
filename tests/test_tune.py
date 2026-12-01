import json

from carprice import tune as tune_mod
from carprice.cli import main
from carprice.evaluate import random_split
from carprice.model import PriceModel
from carprice.synth import generate_listings
from carprice.tune import SEARCH_SPACE, load_params, tune


def test_tune_finds_params_with_early_stopping(tmp_path):
    df = generate_listings(900, seed=10)
    result = tune(df, tmp_path / "p.json", n_iter=3, seed=1)
    params = result["params"]
    assert set(SEARCH_SPACE) <= set(params)
    assert 0 < params["n_estimators"] < tune_mod.MAX_ESTIMATORS  # early stopping kicked in
    assert result["n_fit"] + result["n_val"] == len(df)
    assert load_params(tmp_path / "p.json") == params


def test_tune_never_sees_test_rows(tmp_path, monkeypatch):
    df = generate_listings(600, seed=11)
    train_df, test_df = random_split(df, seed=0)
    seen = set()
    original = PriceModel.fit

    def spy(self, data, seed=0, eval_df=None):
        seen.update(data["listing_id"])
        if eval_df is not None:
            seen.update(eval_df["listing_id"])
        return original(self, data, seed=seed, eval_df=eval_df)

    monkeypatch.setattr(PriceModel, "fit", spy)
    tune(train_df, tmp_path / "p.json", n_iter=1)
    assert not seen & set(test_df["listing_id"])


def test_cli_tune_then_train_with_params(tmp_path):
    params = tmp_path / "p.json"
    assert main(["tune", "--iterations", "2", "--out", str(params)]) == 0
    assert json.loads(params.read_text(encoding="utf-8"))["iterations"] == 2
    assert main(["train", "--params", str(params), "--model", str(tmp_path / "m.joblib")]) == 0
