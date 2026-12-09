# Used-Car Price Predictor (Algeria)

Estimates the fair market asking price of a used car listed in Algeria, gives a
10–90 % price range, and tells whether a listing is overpriced, fair, a good
deal or suspiciously cheap. It also shows similar cars on the market and the
factors that push the price up or down.

## Quick start

```bash
pip install -r requirements-dev.txt
python -m carprice train          # trains on synthetic listings by default
python -m carprice serve          # http://127.0.0.1:8000
```

Or with Docker:

```bash
docker compose up --build                 # API + web page on :8000
docker compose run --rm refresh           # weekly job: scrape -> clean -> train
```

## Pipeline

```bash
python -m carprice scrape urls.txt --out data/raw/listings.jsonl   # polite, robots-aware
python -m carprice clean data/raw/listings.jsonl                    # + reports/cleaning_report.md
python -m carprice tune  --data data/clean/listings.parquet
python -m carprice train --data data/clean/listings.parquet --params models/best_params.json
python -m carprice evaluate --data data/clean/listings.parquet      # reports/comparison.md
python -m carprice refresh data/raw/listings.jsonl                  # versioned model, safe promotion
```

Without real data, `python -m carprice generate-raw` writes messy synthetic raw
listings (prices in millions, wilaya spelling variants, reposts, rentals...) so
every step can be run end to end.

## What the cleaning handles

- **Prices**: "245 millions", "2,45 M", "245", "2 450 000 DA" all become 2 450 000 DA
  (1 "million" = 10 000 DA). Placeholder prices (1, 12345, "négociable") are dropped.
- **Mileage**: "150" on a 10-year-old car becomes 150 000 km; impossible values are rejected.
- **Names**: wilayas mapped to the 58 official names (French, Arabic, codes);
  model aliases such as "golf7" or "GOLF VII" mapped to "Golf 7".
- **Offers that are not sales**: rentals, credit, leasing, exchange, parts.
- **Reposts**: same car, price and hashed phone number; the latest one is kept.
- **Outliers**: prices outside the 1st–99th percentile of their brand.

## Model

- LightGBM on log(price), native categorical features, engineered features
  (age, km per year, region, description flags, rare models grouped per brand).
- Baselines: median price per (model, year) and a ridge regression on log price.
- Price range: 10 % and 90 % quantile models with conformal calibration.
- Explanations: TreeSHAP contributions from LightGBM (`pred_contrib`), shown in DA.
- Evaluation on a random split and a time-based split (train on older listings).

XGBoost, SHAP and Optuna were in the original plan. They are replaced by
LightGBM, its built-in TreeSHAP and random search, which give the same results
with fewer dependencies.

On the synthetic data the ridge baseline is as good as LightGBM, because the
generator is log-linear by construction. Real listings are where the trees
should win; run `evaluate` on real data before drawing conclusions.

## Limits

The data contains **asking prices**, not final sale prices: the model estimates
the typical asking price on the market. Seller names and phone numbers are never
stored (phones are hashed only to detect reposts). Check the listing site's terms
and robots.txt before collecting anything.

## Development

```bash
python -m pytest -q
python -m ruff check . && python -m ruff format --check .
python scripts/browser_check.py      # headless Chromium check of the web page
```

## Layout

```
carprice/    cleaning, features, models, evaluation, API, scraper, refresh, CLI
web/         static page and SVG charts
scraper.toml site-specific scraper settings
scripts/     headless browser check
tests/       pytest suite (offline, with saved sample pages)
```
