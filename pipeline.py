"""Run corpus collection, bilingual retrieval, or evaluation from the command line."""

import argparse
from pathlib import Path

from data_processing import (
    DATA,
    HEADERS,
    OUT,
    ROOT,
    TOKEN_PATTERN,
    collect,
    extract_passages,
    fetch,
    read_jsonl,
    selected_root,
    stable_id,
    stats,
    tokenize,
    translate,
    translate_text,
    write_csv,
    write_jsonl,
)
from retrieval import (
    build_index,
    dcg,
    evaluate,
    make_review,
    pool,
    ranked,
    retrieve,
    search,
)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "translate", "retrieve", "pool", "stats", "evaluate", "search"])
    parser.add_argument("--annotations", type=Path, default=OUT / "annotations.csv")
    parser.add_argument("--query")
    parser.add_argument("--method", choices=["baseline", "bilingual"], default="bilingual")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.annotations)
    elif args.command == "search":
        if not args.query:
            parser.error("search requires --query")
        search(args.query, args.method)
    else:
        {"collect": collect, "translate": translate, "retrieve": retrieve, "pool": pool, "stats": stats}[args.command]()

