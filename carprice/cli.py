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

    p_clean = sub.add_parser("clean", help="raw JSONL -> clean table + cleaning report")
    p_clean.add_argument("raw", nargs="+")
    p_clean.add_argument("--out", default="data/clean/listings.parquet")
    p_clean.add_argument("--reports", default="reports")

    p_train = sub.add_parser("train", help="train the price model")
    p_train.add_argument("--data", help="clean listings CSV/Parquet (default: synthetic)")
    p_train.add_argument("--model", default=str(DEFAULT_MODEL))
    p_train.add_argument("--seed", type=int, default=0)

    p_eval = sub.add_parser("evaluate", help="compare baselines and LightGBM")
    p_eval.add_argument("--data", help="clean listings CSV/Parquet (default: synthetic)")
    p_eval.add_argument("--out", default="reports")
    p_eval.add_argument("--seed", type=int, default=0)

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
    elif args.command == "clean":
        from carprice.clean import run_cleaning
        from carprice.train import REFERENCE_YEAR

        report = run_cleaning(args.raw, args.out, args.reports, REFERENCE_YEAR)
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        from carprice.train import train

        print(json.dumps(train(args.data, args.model, seed=args.seed), indent=2))
    elif args.command == "evaluate":
        from carprice.evaluate import run_evaluation
        from carprice.train import REFERENCE_YEAR, load_listings

        run_evaluation(load_listings(args.data), REFERENCE_YEAR, args.out, seed=args.seed)
        print(open(f"{args.out}/comparison.md", encoding="utf-8").read())
    elif args.command == "serve":
        import uvicorn

        from carprice.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0
