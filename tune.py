from __future__ import annotations

"""Grid search tuning for LocKDE + IGR config values."""

import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import pandas as pd

from train import config_from_args
from utils import evaluate_documents, train_with_holdout


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid search LocKDE + IGR hyperparameters.")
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
    parser.add_argument("--bandwidths", default="300,500,750,1000,1500")
    parser.add_argument("--lambdas", default="0.01,0.05,0.1,0.2")
    parser.add_argument("--scop-tops", default="0,25,50,100,200")
    parser.add_argument("--bandwidth-scalings", default="linear,exponential")
    parser.add_argument("--prediction-combinations", default="sum,product")
    parser.add_argument("--smoothing-epsilons", default="0.0001,0.001,0.01")
    parser.add_argument("--bandwidth-alphas", default="1.0,1.5,2.0,3.0")
    parser.add_argument("--city-weights", default="")
    parser.add_argument("--landmark-weights", default="")
    parser.add_argument("--food-weights", default="")
    parser.add_argument("--weather-weights", default="")
    parser.add_argument("--output", type=Path, default=Path("reports/tuning_results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = config_from_args(args)
    bandwidths = parse_float_list(args.bandwidths)
    lambdas = parse_float_list(args.lambdas)
    scop_tops = parse_int_list(args.scop_tops)
    bandwidth_scalings = parse_str_list(args.bandwidth_scalings)
    prediction_combinations = parse_str_list(args.prediction_combinations)
    smoothing_epsilons = parse_float_list(args.smoothing_epsilons)
    bandwidth_alphas = parse_float_list(args.bandwidth_alphas)
    city_weights = parse_float_list(args.city_weights) or [base_config.entity_prior_weights["city"]]
    landmark_weights = parse_float_list(args.landmark_weights) or [base_config.entity_prior_weights["landmark"]]
    food_weights = parse_float_list(args.food_weights) or [base_config.weak_label_confidence["food_specialty_keywords"]]
    weather_weights = parse_float_list(args.weather_weights) or [base_config.weak_label_confidence["weather_keywords"]]

    rows = []
    for (
        bandwidth,
        lambda_value,
        scop_top,
        bandwidth_scaling,
        prediction_combination,
        smoothing_epsilon,
        bandwidth_alpha,
        city_weight,
        landmark_weight,
        food_weight,
        weather_weight,
    ) in itertools.product(
        bandwidths,
        lambdas,
        scop_tops,
        bandwidth_scalings,
        prediction_combinations,
        smoothing_epsilons,
        bandwidth_alphas,
        city_weights,
        landmark_weights,
        food_weights,
        weather_weights,
    ):
        weak_weights = dict(base_config.weak_label_confidence)
        weak_weights["food_specialty_keywords"] = food_weight
        weak_weights["weather_profile"] = weather_weight
        weak_weights["weather_keywords"] = weather_weight
        entity_weights = dict(base_config.entity_prior_weights)
        entity_weights["city"] = city_weight
        entity_weights["capital"] = max(entity_weights.get("capital", city_weight), city_weight)
        entity_weights["landmark"] = landmark_weight
        config = replace(
            base_config,
            base_bandwidth_km=bandwidth,
            lambda_value=lambda_value,
            scop_top_bigrams=scop_top,
            bandwidth_scaling=bandwidth_scaling,
            prediction_combination=prediction_combination,
            smoothing_epsilon=smoothing_epsilon,
            bandwidth_alpha=bandwidth_alpha,
            weak_label_confidence=weak_weights,
            entity_prior_weights=entity_weights,
        )
        model, train_docs, test_docs = train_with_holdout(config)
        metrics = evaluate_documents(model, test_docs)
        rows.append(
            {
                "base_bandwidth_km": bandwidth,
                "lambda_value": lambda_value,
                "scop_top_bigrams": scop_top,
                "bandwidth_scaling": bandwidth_scaling,
                "prediction_combination": prediction_combination,
                "smoothing_epsilon": smoothing_epsilon,
                "bandwidth_alpha": bandwidth_alpha,
                "city_weight": city_weight,
                "landmark_weight": landmark_weight,
                "food_weight": food_weight,
                "weather_weight": weather_weight,
                "train_documents": len(train_docs),
                "test_documents": len(test_docs),
                **metrics,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values(["median_error_distance_km", "accuracy"], ascending=[True, False])
    frame.to_csv(args.output, index=False, encoding="utf-8")
    print(frame.head(10).to_string(index=False))
    print(f"wrote {len(frame)} rows to {args.output}")


if __name__ == "__main__":
    main()
