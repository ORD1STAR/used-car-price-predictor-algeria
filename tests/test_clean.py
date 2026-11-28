import json

import pandas as pd

from carprice.clean import clean_listings, remove_price_outliers, report_markdown
from carprice.cli import main
from carprice.raw_synth import generate_raw_listings, write_raw

REF = 2026


def raw_frame(**overrides):
    rec = {
        "listing_id": 1,
        "title": "VW golf7 2017",
        "brand": "VW",
        "model": "golf7",
        "year": 2017,
        "mileage": 120,
        "fuel": "Gasoil",
        "gearbox": "manuelle",
        "wilaya": "wilaya de Sétif",
        "price_raw": "380 millions",
        "published_at": "2026-02-01",
        "phone_hash": "h1",
    }
    rec.update(overrides)
    return pd.DataFrame([rec])


def test_single_listing_is_normalized():
    clean, report = clean_listings(raw_frame(), REF)
    row = clean.iloc[0]
    assert (row["brand"], row["model"], row["wilaya"]) == ("Volkswagen", "Golf 7", "Setif")
    assert (row["price"], row["mileage"], row["fuel"]) == (3_800_000, 120_000, "diesel")
    assert report["fixed"] == {"mileage_thousands": 1}


def test_each_rule_has_a_reason():
    cases = {
        "non_sale_rent": {"title": "Location golf7"},
        "unknown_model": {"brand": "Lada", "model": "Niva", "title": "Lada Niva"},
        "invalid_price": {"price_raw": "négociable"},
        "year_out_of_range": {"year": 1975},
        "mileage_impossible": {"mileage": 900_000, "year": 2024},
        "unknown_wilaya": {"wilaya": "Paris"},
    }
    for reason, overrides in cases.items():
        clean, report = clean_listings(raw_frame(**overrides), REF)
        assert clean.empty, reason
        assert report["removed"].get(reason) == 1, (reason, report)


def test_outliers_removed_per_brand():
    df = pd.DataFrame({"brand": ["Kia"] * 100, "price": list(range(1_000_000, 1_100_000, 1_000))})
    df.loc[0, "price"] = 50_000_000
    kept, removed = remove_price_outliers(df)
    assert 50_000_000 not in set(kept["price"])
    assert removed >= 1


def test_full_synthetic_raw_run(tmp_path):
    raw_path = tmp_path / "raw.jsonl"
    write_raw(raw_path, generate_raw_listings(1500, seed=2))
    before = raw_path.read_bytes()
    out = tmp_path / "clean.parquet"
    assert main(["clean", str(raw_path), "--out", str(out), "--reports", str(tmp_path)]) == 0
    assert raw_path.read_bytes() == before

    report = json.loads((tmp_path / "cleaning_report.json").read_text(encoding="utf-8"))
    clean = pd.read_parquet(out)
    assert report["output_rows"] == len(clean)
    assert report["input_rows"] == report["output_rows"] + sum(report["removed"].values())
    for reason in ("duplicate", "invalid_price", "non_sale_rent"):
        assert report["removed"][reason] > 0
    assert clean["wilaya"].isin(["Alger", "Oran", "Setif"]).any()
    assert "| duplicate |" in (tmp_path / "cleaning_report.md").read_text(encoding="utf-8")


def test_report_markdown():
    text = report_markdown({"input_rows": 3, "output_rows": 1, "removed": {"x": 2}, "fixed": {}})
    assert "| x | 2 |" in text
