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

    p_train = sub.add_parser("train", help="train the price model")
    p_train.add_argument("--data", help="clean listings CSV/Parquet (default: synthetic)")
    p_train.add_argument("--model", default=str(DEFAULT_MODEL))
    p_train.add_argument("--seed", type=int, default=0)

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
    elif args.command == "train":
        from carprice.train import train

        print(json.dumps(train(args.data, args.model, seed=args.seed), indent=2))
    elif args.command == "serve":
        import uvicorn

        from carprice.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0
