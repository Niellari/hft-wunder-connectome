"""Create a fixed local split or score a saved model on one split role."""

import argparse
import json
from pathlib import Path

from hft.evaluation import create_local_split, evaluate_local_run, load_local_split
from hft.models import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    split_parser = subparsers.add_parser("create-split")
    split_parser.add_argument("--data", type=Path, required=True)
    split_parser.add_argument("--output", type=Path, required=True)
    split_parser.add_argument("--seed", type=int, default=20261013)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--data", type=Path, required=True)
    run_parser.add_argument("--split", type=Path, required=True)
    run_parser.add_argument("--role", choices=("selection", "holdout"), required=True)
    run_parser.add_argument("--artifact", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "create-split":
        split = create_local_split(args.data, args.output, seed=args.seed)
        print(
            json.dumps(
                {
                    "train": len(split.train),
                    "selection": len(split.selection),
                    "holdout": len(split.holdout),
                }
            )
        )
        return
    split = load_local_split(args.split, args.data)
    report = evaluate_local_run(
        load_model(args.artifact),
        args.data,
        split,
        role=args.role,
        output_dir=args.output,
        model_metadata={"artifact": str(args.artifact.resolve())},
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
