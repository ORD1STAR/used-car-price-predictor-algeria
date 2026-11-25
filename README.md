# Used-Car Price Predictor (Algeria)

Estimates the fair market asking price of a used car listed in Algeria and tells
whether a listing is overpriced, fair or a good deal.

## Quick start

```bash
pip install -r requirements-dev.txt
python -m carprice train          # trains on synthetic listings by default
python -m carprice serve          # http://127.0.0.1:8000
python -m pytest -q
```

Until real listings are collected, the pipeline runs on synthetic listings
(`carprice/synth.py`) that follow a simple market model: new price, yearly
depreciation, mileage, region, gearbox and fuel effects, plus noise.

## Stack

- LightGBM regressor on log(price) with native categorical features
- FastAPI backend (`POST /predict`, `GET /meta`) serving a plain HTML/JS page

## Layout

```
carprice/    package: catalog, synthetic data, model, training, API, CLI
web/         static front end
scripts/     headless browser check
tests/       pytest suite
```
