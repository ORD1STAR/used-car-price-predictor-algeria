"""Cleaning pipeline: raw scraped JSONL -> clean table + report of removed rows."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from carprice.catalog import FUELS, GEARBOXES
from carprice.filters import drop_duplicates, non_sale_reason
from carprice.geo import normalize_wilaya
from carprice.mileage import clean_mileage
from carprice.names import find_brand_model, normalize_brand, normalize_model
from carprice.price import parse_price

MIN_YEAR = 1980
OUTLIER_MIN_GROUP = 20
CLEAN_COLUMNS = [
    "listing_id",
    "brand",
    "model",
    "year",
    "mileage",
    "fuel",
    "gearbox",
    "wilaya",
    "price",
    "published_at",
    "title",
    "description",
    "seller_type",
    "phone_hash",
]

FUEL_ALIASES = {"gasoil": "diesel", "gazoil": "diesel", "gaz": "gpl", "sirghaz": "gpl"}
GEARBOX_ALIASES = {"manual": "manuelle", "auto": "automatique", "automatic": "automatique"}


def _norm_choice(value, choices, aliases) -> str:
    v = str(value or "").strip().lower()
    v = aliases.get(v, v)
    return v if v in choices else "unknown"


def read_raw(paths: list[str | Path]) -> pd.DataFrame:
    records = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    return pd.DataFrame(records)


def clean_listings(raw: pd.DataFrame, reference_year: int) -> tuple[pd.DataFrame, dict]:
    """Apply every cleaning rule; return the clean frame and the report."""
    removed: Counter[str] = Counter()
    fixed: Counter[str] = Counter()
    rows = []
    for rec in raw.to_dict("records"):
        title, desc = rec.get("title") or "", rec.get("description") or ""
        reason = non_sale_reason(title, desc)
        if reason:
            removed[f"non_sale_{reason}"] += 1
            continue

        brand = normalize_brand(rec.get("brand"))
        model = normalize_model(brand, rec.get("model")) if brand else None
        if not (brand and model):
            t_brand, t_model = find_brand_model(title)
            brand, model = brand or t_brand, model or (t_model if t_brand == brand else None)
        if not (brand and model):
            removed["unknown_model"] += 1
            continue

        price = parse_price(rec.get("price_raw", rec.get("price")))
        if price is None:
            removed["invalid_price"] += 1
            continue

        try:
            year = int(rec.get("year"))
        except (TypeError, ValueError):
            year = None
        if year is None or not MIN_YEAR <= year <= reference_year:
            removed["year_out_of_range"] += 1
            continue

        mileage, status = clean_mileage(rec.get("mileage"), year, reference_year)
        if mileage is None:
            removed[f"mileage_{status}"] += 1
            continue
        if status == "fixed_thousands":
            fixed["mileage_thousands"] += 1

        wilaya = normalize_wilaya(rec.get("wilaya"))
        if wilaya is None:
            removed["unknown_wilaya"] += 1
            continue

        rows.append(
            {
                "listing_id": rec.get("listing_id"),
                "brand": brand,
                "model": model,
                "year": year,
                "mileage": mileage,
                "fuel": _norm_choice(rec.get("fuel"), FUELS, FUEL_ALIASES),
                "gearbox": _norm_choice(rec.get("gearbox"), GEARBOXES, GEARBOX_ALIASES),
                "wilaya": wilaya,
                "price": price,
                "published_at": rec.get("published_at"),
                "title": title,
                "description": desc,
                "seller_type": rec.get("seller_type") or "unknown",
                "phone_hash": rec.get("phone_hash"),
            }
        )

    clean = pd.DataFrame(rows, columns=CLEAN_COLUMNS)
    clean, n_dup = drop_duplicates(clean)
    removed["duplicate"] += n_dup
    clean, n_out = remove_price_outliers(clean)
    removed["price_outlier"] += n_out
    clean = clean.reset_index(drop=True)

    report = {
        "input_rows": int(len(raw)),
        "output_rows": int(len(clean)),
        "removed": dict(sorted(removed.items())),
        "fixed": dict(fixed),
    }
    return clean, report


def remove_price_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop prices outside the 1st-99th percentile of their brand (brands with 20+ rows)."""
    keep = pd.Series(True, index=df.index)
    for _, group in df.groupby("brand"):
        if len(group) < OUTLIER_MIN_GROUP:
            continue
        low, high = group["price"].quantile([0.01, 0.99])
        keep[group.index] = group["price"].between(low, high)
    return df[keep], int((~keep).sum())


def report_markdown(report: dict) -> str:
    lines = [
        "# Cleaning report",
        "",
        f"- input rows: {report['input_rows']}",
        f"- output rows: {report['output_rows']}",
        "",
        "| Reason | Removed |",
        "|--------|---------|",
    ]
    lines += [f"| {reason} | {n} |" for reason, n in report["removed"].items()]
    if report["fixed"]:
        lines += ["", "| Fix | Rows |", "|-----|------|"]
        lines += [f"| {fix} | {n} |" for fix, n in report["fixed"].items()]
    return "\n".join(lines) + "\n"


def run_cleaning(
    raw_paths: list[str | Path], out_path: str | Path, report_dir: str | Path, reference_year: int
) -> dict:
    clean, report = clean_listings(read_raw(raw_paths), reference_year)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        clean.to_parquet(out_path, index=False)
    else:
        clean.to_csv(out_path, index=False, lineterminator="\n")
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_dir / "cleaning_report.md").write_text(report_markdown(report), encoding="utf-8")
    return report
