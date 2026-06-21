from __future__ import annotations

"""Evaluation CLI: holdout, cross-validation, and query-type synthetic tweets."""

import argparse
import json
from pathlib import Path

from train import config_from_args
from utils import (
    cross_validate_config,
    evaluate_documents,
    evaluate_synthetic_tweets,
    generate_synthetic_tweets,
    load_synthetic_tweets_csv,
    synthetic_confusion_report,
    train_with_holdout,
    write_synthetic_tweets_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LocKDE + IGR with holdout, CV, and query-type tweets.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--lambda-value", type=float)
    parser.add_argument("--scop-delta-km", type=float)
    parser.add_argument("--scop-top-bigrams", type=int)
    parser.add_argument("--scop-min-bigram-docs", type=int)
    parser.add_argument("--base-bandwidth-km", type=float)
    parser.add_argument("--test-size", type=float)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--include-context-terms", action="store_true")
    parser.add_argument("--no-context-leakage", action="store_true")
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--write-tweets-test", action="store_true")
    parser.add_argument("--confusion-output", type=Path, default=Path("reports/query_type_confusion.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    if args.folds:
        print(json.dumps(cross_validate_config(config, folds=args.folds), ensure_ascii=False, indent=2))
        return

    model, _, test_docs = train_with_holdout(config)
    payload: dict[str, object] = {"holdout": evaluate_documents(model, test_docs)}
    if args.synthetic or args.write_tweets_test:
        tweets = load_synthetic_tweets_csv(config.tweets_test_path)
        if not tweets:
            tweets = generate_synthetic_tweets(test_docs, random_seed=config.random_seed)
        if args.write_tweets_test:
            write_synthetic_tweets_csv(tweets, config.tweets_test_path)
        payload["synthetic_by_query_type"] = evaluate_synthetic_tweets(model, tweets)
        confusion = synthetic_confusion_report(model, tweets)
        if not confusion.empty:
            args.confusion_output.parent.mkdir(parents=True, exist_ok=True)
            confusion.to_csv(args.confusion_output, index=False, encoding="utf-8")
            payload["confusion_report"] = str(args.confusion_output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
