"""Validate registry records and generate a compact, deduplicated JSONL index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REQUIRED = {"experiment_id", "author", "source", "model", "features", "protocol", "scores", "artifacts", "status", "conclusion", "limitations"}


def load_records(path: Path) -> list[dict[str, object]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [str(item.get("experiment_id", "")) for item in records]
    if not records or len(ids) != len(set(ids)):
        raise ValueError("records must be nonempty and have unique experiment_id values")
    for record in records:
        if set(record) != REQUIRED or not isinstance(record["scores"], dict):
            raise ValueError(f"invalid registry record: {record.get('experiment_id', '<missing>')}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--records", type=Path, default=here / "records.jsonl")
    parser.add_argument("--output", type=Path, default=here / "index.jsonl")
    args = parser.parse_args()
    records = load_records(args.records)
    compact = [{key: item[key] for key in ("experiment_id", "author", "model", "features", "protocol", "scores", "source", "artifacts", "status", "conclusion", "limitations")} for item in sorted(records, key=lambda row: str(row["experiment_id"]))]
    args.output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in compact), encoding="utf-8")
    print(f"wrote {len(compact)} unique experiment records to {args.output}")


if __name__ == "__main__":
    main()
