from __future__ import annotations

"""Project validation gate for LocKDE changes.

Runs train/evaluate/pytest and fails when query-type metrics cross configured thresholds.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from train import config_from_args
from utils import (
    evaluate_synthetic_tweets,
    generate_synthetic_tweets,
    load_synthetic_tweets_csv,
    synthetic_confusion_report,
    train_with_holdout,
    write_synthetic_tweets_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LocKDE validation gate.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--include-context-terms", action="store_true")
    parser.add_argument("--no-context-leakage", action="store_true")
    parser.add_argument("--min-city-acc500", type=float, default=0.30)
    parser.add_argument("--max-landmark-med-km", type=float, default=3500.0)
    parser.add_argument("--confusion-output", type=Path, default=Path("reports/query_type_confusion.csv"))
    parser.add_argument("--skip-pytest", action="store_true")
    return parser.parse_args()


def run_pytest() -> None:
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)


def metric_value(metrics: dict[str, object], query_type: str, key: str, default: float = 0.0) -> float:
    group = metrics.get(query_type, {})
    if isinstance(group, dict):
        return float(group.get(key, default))
    return default


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    model, _, test_docs = train_with_holdout(config)
    tweets = load_synthetic_tweets_csv(config.tweets_test_path)
    if not tweets:
        tweets = generate_synthetic_tweets(test_docs, random_seed=config.random_seed)
        write_synthetic_tweets_csv(tweets, config.tweets_test_path)
    metrics = evaluate_synthetic_tweets(model, tweets)
    confusion = synthetic_confusion_report(model, tweets)
    if not confusion.empty:
        args.confusion_output.parent.mkdir(parents=True, exist_ok=True)
        confusion.to_csv(args.confusion_output, index=False, encoding="utf-8")

    city_acc500 = metric_value(metrics, "city", "accuracy_at_500km")
    landmark_med = metric_value(metrics, "landmark", "median_entity_error_distance_km", default=10**9)
    failures = []
    if city_acc500 < args.min_city_acc500:
        failures.append(f"city accuracy_at_500km {city_acc500:.4f} < {args.min_city_acc500:.4f}")
    if landmark_med > args.max_landmark_med_km:
        failures.append(f"landmark median_entity_error_distance_km {landmark_med:.2f} > {args.max_landmark_med_km:.2f}")
    if not args.skip_pytest:
        run_pytest()
    print(json.dumps({"synthetic_by_query_type": metrics, "failures": failures}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
