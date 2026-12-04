# Features roadmap

Ordered from simplest to most complex. Each feature is checked off only when all
of its acceptance criteria hold and tests cover them.

## 1. Wilaya normalization
Map free-text wilaya names to the 58 official wilayas.
- [x] Reference list of the 58 official wilayas with their codes
- [x] Accents, case, "wilaya de", Arabic names and codes ("16") map to the official name
- [x] Unknown values return `None`

## 2. Model name normalization
Canonical model names from messy titles ("golf7", "GOLF VII", "Golf 7 highline").
- [x] Mapping table of aliases per brand
- [x] Roman numerals and missing spaces are handled
- [x] Unknown models return `None`, never a wrong guess

## 3. Price parsing
Parse raw price text into DA, detecting units.
- [x] "245 millions", "2.45 M", "245" (millions of centimes) and "2 450 000 DA" all give 2 450 000
- [x] Fake or missing prices (0, 1, 12345, "négociable", "appelez") return `None`
- [x] Unit rule is documented and tested on edge values

## 4. Mileage cleaning
Fix and reject mileage values using the car age.
- [x] Values written in thousands ("150" for a 10-year-old car) become 150 000
- [x] Impossible values (e.g. 400 000 km on a 2-year-old car) are rejected
- [x] Missing mileage stays missing

## 5. Rent, lease and credit filter
Drop listings that are not plain sales.
- [x] Keyword rules in French, Darija and Arabic (location, kra, crédit, تقسيط ...)
- [x] Rule returns the matched reason
- [x] Normal sale titles are not filtered

## 6. Duplicate detection
Detect reposted cars.
- [x] Key on (brand, model, year, mileage, wilaya, price, phone hash)
- [x] Latest publication is kept
- [x] Phone numbers are only used hashed, never stored

## 7. Cleaning pipeline and report
`clean` command: raw JSONL → clean Parquet + cleaning report.
- [x] Applies rules 1–6, year range and per-brand 1–99 percentile outlier rule
- [x] Report counts removed rows per reason (JSON and markdown)
- [x] Raw files are never modified

## 8. Feature engineering
Extra features for the model.
- [x] `km_per_year`, region group (north, highlands, south)
- [x] Description flags: first hand, imported, full options, accident, papers ok
- [x] Rare models (< 20 listings) fall back to `<brand> other`

## 9. Baselines
Reference models before the GBDT.
- [x] Median price per (model, year) with brand-level fallback
- [x] Linear regression on log price with a few features
- [x] Same `predict(df)` interface as the main model

## 10. Evaluation and comparison
Metrics and a comparison table across models.
- [x] MAE (DA), MAPE, R² on log price
- [x] Error by price bucket and by brand
- [x] `evaluate` command writes `reports/metrics.json` and `reports/comparison.md`

## 11. Time-based split
Train on older listings, test on the newest.
- [x] Split by `published_at` with a configurable cutoff share
- [x] Reported next to the random split in the comparison
- [x] Rejects data without dates with a clear error

## 12. Hyperparameter search
Random search with early stopping on a validation set.
- [x] Searches depth/leaves, learning rate, estimators, subsample, colsample, min child samples
- [x] Uses early stopping; the test set is never used
- [x] Best params saved to JSON and reused by `train --params`

## 13. Price range (quantile models)
10% and 90% quantile models, conformally calibrated, for a confidence range.
- [x] Range is ordered (low ≤ median ≤ high) for every prediction
- [x] Empirical coverage on validation is reported
- [x] Saved together with the main model

## 14. Verdict logic
Overpriced / fair / good deal / suspiciously cheap.
- [x] Thresholds +15%, −15%, −40% as in the plan
- [x] Uses the quantile range: inside the range is never "overpriced"
- [x] `/predict` returns range, gap and verdict when a price is given

## 15. Explanations
Top factors pushing the price up or down for one car.
- [x] Uses LightGBM TreeSHAP contributions (`pred_contrib`)
- [x] Contributions are converted to DA and sum to the prediction
- [x] `/predict` returns the top factors

## 16. Similar cars
Nearest listings for comparison.
- [ ] Same brand and model first, then year, mileage, fuel (scaled)
- [ ] `GET /similar` returns up to 20 listings without personal data
- [ ] Falls back to the brand when the model has few listings

## 17. Result card
Verdict, range and gap in the web page.
- [ ] Big verdict with colour per class
- [ ] Price range shown as "x – y DA"
- [ ] Headless browser check covers the verdict

## 18. Charts
SVG charts without external libraries.
- [ ] Scatter of mileage vs price for similar cars, user car highlighted, predicted price line
- [ ] Bar chart of the top factors (up = green, down = red)
- [ ] Headless browser check verifies both charts render

## 19. Scraper
Polite collector writing raw JSONL.
- [ ] Respects robots.txt, ≥ 1 s between requests, clear user agent, retry with backoff
- [ ] Parser for listing JSON/HTML tested on saved sample pages, no network in tests
- [ ] Seller names and phone numbers are never stored

## 20. Docker and weekly refresh
Deployment and a scheduled retrain.
- [ ] Dockerfile and docker-compose.yml (API serving the web page)
- [ ] `refresh` command: scrape → clean → train → versioned model directory with metrics
- [ ] New model is only promoted when its MAPE is not worse than the current one
