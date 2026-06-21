from __future__ import annotations

"""CLI huấn luyện LocKDE + IGR từ dataset kde_country_geo_keywords.

Artifacts sinh ra theo cấu trúc demo trong file .md:
- model.pkl: toàn bộ model dùng cho dự đoán,
- term_cell_probs.pkl: p_t(c) cho từng term,
- igr_scores.pkl: IGR của từng term,
- grid.pkl: tập grid cell C.
"""

import argparse
import json
import pickle
from pathlib import Path

from utils import (
    compare_unigram_only_with_scop,
    evaluate_documents,
    evaluate_synthetic_tweets,
    generate_synthetic_tweets,
    load_model_config,
    ModelConfig,
    write_synthetic_tweets_csv,
    train_lockde_model,
    train_with_holdout,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the LocKDE + IGR tweet-location demo model.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--lambda-value", type=float)
    parser.add_argument("--scop-delta-km", type=float)
    parser.add_argument("--scop-top-bigrams", type=int)
    parser.add_argument("--scop-min-bigram-docs", type=int)
    parser.add_argument("--base-bandwidth-km", type=float)
    parser.add_argument("--smoothing-epsilon", type=float)
    parser.add_argument("--bandwidth-scaling", choices=["linear", "exponential"])
    parser.add_argument("--bandwidth-alpha", type=float)
    parser.add_argument("--prediction-combination", choices=["sum", "product"])
    parser.add_argument("--scop-selection-mode", choices=["top_k", "monte_carlo"])
    parser.add_argument("--scop-monte-carlo-samples", type=int)
    parser.add_argument("--scop-confidence", type=float)
    parser.add_argument("--test-size", type=float)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--include-context-terms", action="store_true", help="Allow country/capital/ISO context terms in pseudo-documents.")
    parser.add_argument("--no-context-leakage", action="store_true", help="Disable automatic country/capital/ISO context terms.")
    parser.add_argument("--unigram-only", action="store_true", help="Train LocKDE using unigrams only.")
    parser.add_argument("--compare", action="store_true", help="Print unigram-only vs SCoP-bigram evaluation.")
    parser.add_argument("--write-tweets-test", action="store_true", help="Generate data/tweets_test.csv grouped by query type.")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> ModelConfig:
    config = load_model_config(args.config)
    include_context_terms = config.include_context_terms
    if getattr(args, "include_context_terms", False):
        include_context_terms = True
    if getattr(args, "no_context_leakage", False):
        include_context_terms = False
    data_path = getattr(args, "data", None)
    lambda_arg = getattr(args, "lambda_value", None)
    scop_delta_arg = getattr(args, "scop_delta_km", None)
    scop_top_arg = getattr(args, "scop_top_bigrams", None)
    scop_min_arg = getattr(args, "scop_min_bigram_docs", None)
    base_bandwidth_arg = getattr(args, "base_bandwidth_km", None)
    test_size_arg = getattr(args, "test_size", None)
    random_seed_arg = getattr(args, "random_seed", None)
    smoothing_epsilon = getattr(args, "smoothing_epsilon", None)
    bandwidth_scaling = getattr(args, "bandwidth_scaling", None)
    bandwidth_alpha = getattr(args, "bandwidth_alpha", None)
    prediction_combination = getattr(args, "prediction_combination", None)
    scop_selection_mode = getattr(args, "scop_selection_mode", None)
    scop_monte_carlo_samples = getattr(args, "scop_monte_carlo_samples", None)
    scop_confidence = getattr(args, "scop_confidence", None)
    return ModelConfig(
        data_path=data_path or config.data_path,
        geonames_path=config.geonames_path,
        geonames_cache_path=config.geonames_cache_path,
        osm_cache_path=config.osm_cache_path,
        tweets_test_path=config.tweets_test_path,
        max_geonames_rows=config.max_geonames_rows,
        min_city_population=config.min_city_population,
        max_cities_per_country=config.max_cities_per_country,
        max_landmarks_per_country=config.max_landmarks_per_country,
        use_osm_features=config.use_osm_features,
        max_osm_rows=config.max_osm_rows,
        max_osm_features_per_country=config.max_osm_features_per_country,
        lambda_value=lambda_arg if lambda_arg is not None else config.lambda_value,
        scop_delta_km=scop_delta_arg if scop_delta_arg is not None else config.scop_delta_km,
        scop_top_bigrams=scop_top_arg if scop_top_arg is not None else config.scop_top_bigrams,
        scop_min_bigram_docs=scop_min_arg
        if scop_min_arg is not None
        else config.scop_min_bigram_docs,
        base_bandwidth_km=base_bandwidth_arg if base_bandwidth_arg is not None else config.base_bandwidth_km,
        include_context_terms=include_context_terms,
        test_size=test_size_arg if test_size_arg is not None else config.test_size,
        random_seed=random_seed_arg if random_seed_arg is not None else config.random_seed,
        context_vector_dim=config.context_vector_dim,
        contextual_weight=config.contextual_weight,
        ner_weight=config.ner_weight,
        common_term_penalty=config.common_term_penalty,
        exact_phrase_boost=config.exact_phrase_boost,
        smoothing_epsilon=smoothing_epsilon if smoothing_epsilon is not None else config.smoothing_epsilon,
        bandwidth_scaling=bandwidth_scaling or config.bandwidth_scaling,
        bandwidth_alpha=bandwidth_alpha if bandwidth_alpha is not None else config.bandwidth_alpha,
        prediction_combination=prediction_combination or config.prediction_combination,
        scop_selection_mode=scop_selection_mode or config.scop_selection_mode,
        scop_monte_carlo_samples=scop_monte_carlo_samples
        if scop_monte_carlo_samples is not None
        else config.scop_monte_carlo_samples,
        scop_confidence=scop_confidence if scop_confidence is not None else config.scop_confidence,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
        ner_backend=config.ner_backend,
        spacy_model=config.spacy_model,
        weak_label_confidence=config.weak_label_confidence,
        entity_prior_weights=config.entity_prior_weights,
        query_type_weights=config.query_type_weights,
        stopwords=config.stopwords,
    )


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    # include_bigrams=False tạo baseline unigram-only để so sánh với SCoP.
    model, train_docs, test_docs = train_with_holdout(config, include_bigrams=not args.unigram_only)
    holdout_metrics = evaluate_documents(model, test_docs)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    # Lưu nhiều artifact nhỏ ngoài model.pkl để dễ inspect công thức trong demo.
    with (args.model_dir / "model.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    with (args.model_dir / f"model_{model.metadata['config_hash']}.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    with (args.model_dir / "term_cell_probs.pkl").open("wb") as handle:
        pickle.dump({term: item.cell_probs for term, item in model.term_models.items()}, handle)
    with (args.model_dir / "igr_scores.pkl").open("wb") as handle:
        pickle.dump({term: item.information_gain_ratio for term, item in model.term_models.items()}, handle)
    with (args.model_dir / "grid.pkl").open("wb") as handle:
        pickle.dump(model.grid, handle)
    print(
        "trained "
        f"{model.metadata['documents']} documents, "
        f"{model.metadata['cells']} cells, "
        f"{model.metadata['terms']} terms, "
        f"{model.metadata['candidate_bigrams']} candidate bigrams, "
        f"{model.metadata['selected_bigrams']} SCoP bigrams"
    )
    print(
        "holdout "
        f"{len(train_docs)} train documents, "
        f"{len(test_docs)} test documents, "
        f"MED={holdout_metrics['median_error_distance_km']:.2f}km, "
        f"extrapolated_MED={holdout_metrics['median_extrapolated_error_distance_km']:.2f}km, "
        f"accuracy={holdout_metrics['accuracy']:.4f}"
    )
    if args.write_tweets_test:
        tweets = generate_synthetic_tweets(test_docs, random_seed=config.random_seed)
        write_synthetic_tweets_csv(tweets, config.tweets_test_path)
        synthetic_metrics = evaluate_synthetic_tweets(model, tweets)
        print(f"wrote {len(tweets)} synthetic tweets to {config.tweets_test_path}")
        print(json.dumps(synthetic_metrics, ensure_ascii=False, indent=2))
    if args.compare:
        # Chạy đánh giá paired: unigram-only vs unigram + top spatial bigrams.
        comparison = compare_unigram_only_with_scop(config=config)
        print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
