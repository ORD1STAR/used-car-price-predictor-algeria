"""Command line entry point: `python -m carprice <command>`."""

import argparse
import json

from carprice.train import DEFAULT_MODEL


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="carprice")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="write synthetic listings to CSV")
    p_gen.add_argument("--out", default="data/clean/synthetic.csv")
    p_gen.add_argument("-n", type=int, default=3000)
    p_gen.add_argument("--seed", type=int, default=0)

    p_raw = sub.add_parser("generate-raw", help="write messy synthetic raw listings (JSONL)")
    p_raw.add_argument("--out", default="data/raw/synthetic.jsonl")
    p_raw.add_argument("-n", type=int, default=3000)
    p_raw.add_argument("--seed", type=int, default=0)

    p_scrape = sub.add_parser("scrape", help="collect listings politely into raw JSONL")
    p_scrape.add_argument("urls_file", help="text file with one listing URL per line")
    p_scrape.add_argument("--out", default="data/raw/listings.jsonl")
    p_scrape.add_argument("--config", default=None)

    p_clean = sub.add_parser("clean", help="raw JSONL -> clean table + cleaning report")
    p_clean.add_argument("raw", nargs="+")
    p_clean.add_argument("--out", default="data/clean/listings.parquet")
    p_clean.add_argument("--reports", default="reports")

    p_train = sub.add_parser("train", help="train the price model")
    p_train.add_argument("--data", help="clean listings CSV/Parquet (default: synthetic)")
    p_train.add_argument("--model", default=str(DEFAULT_MODEL))
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--params", help="JSON file written by `tune`")

    p_tune = sub.add_parser("tune", help="random search with early stopping")
    p_tune.add_argument("--data", help="clean listings CSV/Parquet (default: synthetic)")
    p_tune.add_argument("--out", default="models/best_params.json")
    p_tune.add_argument("--iterations", type=int, default=20)
    p_tune.add_argument("--seed", type=int, default=0)

    p_eval = sub.add_parser("evaluate", help="compare baselines and LightGBM")
    p_eval.add_argument("--data", help="clean listings CSV/Parquet (default: synthetic)")
    p_eval.add_argument("--out", default="reports")
    p_eval.add_argument("--seed", type=int, default=0)

    p_ref = sub.add_parser("refresh", help="(scrape) -> clean -> train -> versioned model")
    p_ref.add_argument("raw", nargs="+", help="raw JSONL files (scraped listings are appended)")
    p_ref.add_argument("--urls", help="listing URLs to scrape first (optional)")
    p_ref.add_argument("--models", default="models")
    p_ref.add_argument("--work", default="data")

    p_serve = sub.add_parser("serve", help="run the API and web page")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "generate":
        from pathlib import Path

        from carprice.synth import generate_listings

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        generate_listings(args.n, seed=args.seed).to_csv(out, index=False, lineterminator="\n")
        print(f"wrote {args.n} listings to {out}")
    elif args.command == "generate-raw":
        from carprice.raw_synth import generate_raw_listings, write_raw

        records = generate_raw_listings(args.n, seed=args.seed)
        write_raw(args.out, records)
        print(f"wrote {len(records)} raw listings to {args.out}")
    elif args.command == "scrape":
        from pathlib import Path

        from carprice.scraper import DEFAULT_CONFIG, PoliteClient, ScraperConfig, scrape

        config = ScraperConfig.load(args.config or DEFAULT_CONFIG)
        urls = [u.strip() for u in Path(args.urls_file).read_text().splitlines() if u.strip()]
        print(json.dumps(scrape(urls, args.out, PoliteClient(config)), indent=2))
    elif args.command == "clean":
        from carprice.clean import run_cleaning
        from carprice.train import REFERENCE_YEAR

        report = run_cleaning(args.raw, args.out, args.reports, REFERENCE_YEAR)
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        from carprice.train import train

        params = None
        if args.params:
            from carprice.tune import load_params

            params = load_params(args.params)
        print(json.dumps(train(args.data, args.model, seed=args.seed, params=params), indent=2))
    elif args.command == "tune":
        from carprice.evaluate import random_split
        from carprice.train import load_listings
        from carprice.tune import tune

        train_df, _test = random_split(load_listings(args.data), args.seed)
        result = tune(train_df, args.out, n_iter=args.iterations, seed=args.seed)
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate":
        from carprice.evaluate import run_evaluation
        from carprice.train import REFERENCE_YEAR, load_listings

        run_evaluation(load_listings(args.data), REFERENCE_YEAR, args.out, seed=args.seed)
        print(open(f"{args.out}/comparison.md", encoding="utf-8").read())
    elif args.command == "refresh":
        from pathlib import Path

        from carprice.refresh import refresh

        if args.urls and Path(args.urls).exists():
            from carprice.scraper import PoliteClient, ScraperConfig, scrape

            urls = [u.strip() for u in Path(args.urls).read_text().splitlines() if u.strip()]
            scrape(urls, args.raw[0], PoliteClient(ScraperConfig.load()))
        print(json.dumps(refresh(args.raw, args.models, args.work), indent=2))
    elif args.command == "serve":
        import uvicorn

        from carprice.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0
