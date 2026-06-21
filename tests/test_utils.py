from __future__ import annotations

import math

import numpy as np
import pandas as pd

from utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_BASE_BANDWIDTH_KM,
    build_grid,
    compare_unigram_only_with_scop,
    create_train_test_split,
    detect_query_type,
    entropy,
    evaluate_synthetic_tweets,
    extract_unigrams_and_bigrams,
    generate_synthetic_tweets,
    kde_density_at_cells,
    load_country_documents,
    load_model_config,
    load_osm_documents,
    load_training_documents,
    locality_adapted_bandwidth,
    predict_location,
    predict_batch_frame,
    scott_bandwidth,
    select_scop_bigrams,
    term_type,
    train_lockde_model,
    write_osm_feature_cache,
    _parse_simple_yaml,
)


def test_tokenization_extracts_unigrams_and_bigrams() -> None:
    terms = extract_unigrams_and_bigrams("coffee near Eiffel Tower")
    assert "coffee" in terms
    assert "eiffel" in terms
    assert "eiffel tower" in terms
    assert "coffee near eiffel tower" in terms
    assert term_type("eiffel tower") == "bigram"
    assert term_type("coffee near eiffel tower") == "4gram"


def test_entropy_ignores_zero_probabilities() -> None:
    assert math.isclose(entropy([0.5, 0.5, 0.0]), math.log(2.0))


def test_scott_and_igr_bandwidth_match_markdown_formula() -> None:
    assert math.isclose(scott_bandwidth(64), 64 ** (-1 / 6))
    igr = 0.25
    lambda_value = 0.10
    assert math.isclose(
        locality_adapted_bandwidth(64, igr, lambda_value),
        DEFAULT_BASE_BANDWIDTH_KM * scott_bandwidth(64) * (1 - igr + lambda_value),
    )
    alpha = 2.0
    assert math.isclose(
        locality_adapted_bandwidth(64, igr, lambda_value, scaling="exponential", alpha=alpha),
        DEFAULT_BASE_BANDWIDTH_KM * scott_bandwidth(64) * math.exp(-alpha * igr) + lambda_value,
    )


def test_dataset_loads_as_geotagged_documents() -> None:
    documents = load_country_documents(DEFAULT_DATA_PATH, include_context_terms=False)
    assert len(documents) >= 200
    assert all(-90 <= document.lat <= 90 and -180 <= document.lng <= 180 for document in documents)
    assert any("paris" in document.terms for document in documents)
    french_food_docs = [
        document
        for document in documents
        if document.country_name == "France" and document.source_field == "food_specialty_keywords"
    ]
    assert french_food_docs
    assert all("france" not in document.terms and "paris" not in document.terms for document in french_food_docs)


def test_kde_cell_probabilities_are_normalized() -> None:
    documents = load_country_documents(DEFAULT_DATA_PATH, include_context_terms=False)
    cells = list(build_grid(documents).values())[:3]
    points = np.array([(documents[0].lat, documents[0].lng)], dtype=float)
    probabilities = kde_density_at_cells(points, cells, bandwidth=1.0)
    assert math.isclose(sum(probabilities.values()), 1.0)
    assert probabilities[documents[0].cell_id] == max(probabilities.values())
    smoothed = kde_density_at_cells(points, cells, bandwidth=1.0, smoothing_epsilon=0.001)
    assert math.isclose(sum(smoothed.values()), 1.0)
    assert all(probability > 0.0 for probability in smoothed.values())


def test_model_trains_and_predicts_known_country_keyword() -> None:
    model = train_lockde_model(DEFAULT_DATA_PATH)
    result = predict_location("walking around Paris and Eiffel Tower", model)
    assert result.predicted_cell.label == "France"
    assert result.predicted_region == "Europe"
    assert result.predicted_subregion == "Western Europe"
    assert -90 <= result.extrapolated_lat <= 90
    assert -180 <= result.extrapolated_lng <= 180
    assert result.score > 0
    assert any(term in result.matched_terms for term in {"paris", "eiffel"})
    assert all(item.hybrid_weight >= 0 for item in result.contributions)
    assert any(item.entity_type in {"city", "landmark"} for item in result.contributions)
    assert "eiffel tower" in result.exact_phrase_terms
    assert any(item.term == "eiffel tower" and item.exact_phrase_score > 0 for item in result.contributions)


def test_model_rejects_text_without_known_terms() -> None:
    model = train_lockde_model(DEFAULT_DATA_PATH)
    try:
        predict_location("zzzxqv unmatched synthetic token", model)
    except ValueError as exc:
        assert "No trained KDE terms matched" in str(exc)
    else:
        raise AssertionError("Prediction should fail when no term matches the trained KDE model")


def test_scop_simplified_selects_top_spatial_bigrams() -> None:
    points = {
        "alpha": np.array([[0.0, 0.0], [0.0, 0.2]], dtype=float),
        "beta": np.array([[30.0, 30.0], [30.0, 30.2]], dtype=float),
        "alpha beta": np.array([[0.0, 0.0], [0.0, 0.2], [0.0, 0.3]], dtype=float),
        "weak pair": np.array([[0.0, 0.0], [70.0, 70.0]], dtype=float),
    }
    selected, k_scores = select_scop_bigrams(points, delta_km=100.0, top_n=1, min_docs=2)
    assert selected["alpha beta"] is True
    assert selected["weak pair"] is False
    assert k_scores["alpha beta"] > k_scores["weak pair"]


def test_scop_monte_carlo_selects_bigram_outside_unigram_band() -> None:
    points = {
        "alpha": np.array(
            [
                [0.00, 0.00],
                [0.01, 0.01],
                [0.02, 0.02],
                [30.0, 30.0],
                [-30.0, -30.0],
                [50.0, -40.0],
                [-50.0, 40.0],
                [70.0, 10.0],
                [-70.0, -10.0],
            ],
            dtype=float,
        ),
        "beta": np.array([[10.0, 10.0], [-10.0, -10.0], [40.0, 40.0]], dtype=float),
        "alpha beta": np.array([[0.00, 0.00], [0.01, 0.01], [0.02, 0.02]], dtype=float),
    }
    selected, k_scores = select_scop_bigrams(
        points,
        delta_km=10.0,
        top_n=5,
        min_docs=2,
        selection_mode="monte_carlo",
        monte_carlo_samples=49,
        confidence=0.80,
        random_seed=7,
    )
    assert selected["alpha beta"] is True
    assert k_scores["alpha beta"] > 0.0


def test_unigram_only_model_excludes_simplified_scop_bigrams() -> None:
    unigram_model = train_lockde_model(DEFAULT_DATA_PATH, include_bigrams=False)
    scop_model = train_lockde_model(DEFAULT_DATA_PATH, scop_top_bigrams=25)
    assert all(item.term_type == "unigram" for item in unigram_model.term_models.values())
    assert unigram_model.metadata["selected_bigrams"] == 0
    assert scop_model.metadata["selected_bigrams"] == 25


def test_compare_unigram_only_with_scop_returns_metrics() -> None:
    comparison = compare_unigram_only_with_scop(DEFAULT_DATA_PATH, scop_top_bigrams=10)
    assert "unigram_only" in comparison
    assert "scop_bigrams" in comparison
    assert "delta" in comparison
    assert comparison["metadata"]["selected_bigrams"] == 10
    assert comparison["metadata"]["test_documents"] > 0
    assert "median_extrapolated_error_distance_km" in comparison["scop_bigrams"]
    assert "weighted_accuracy_at_500km" in comparison["scop_bigrams"]


def test_weak_labels_and_context_metadata_are_trained() -> None:
    model = train_lockde_model(DEFAULT_DATA_PATH, scop_top_bigrams=10)
    assert model.metadata["weak_labeling"] == "field_confidence_weighted"
    assert model.metadata["hierarchical_prediction"] is True
    assert model.metadata["kde_extrapolation"] is True
    paris = model.term_models["paris"]
    assert 0 < paris.weak_label_confidence <= 1
    assert paris.context_vector is not None
    assert paris.entity_type in {"city", "capital", "landmark", "country", "context"}
    assert "eiffel tower" in model.exact_phrase_index


def test_holdout_split_excludes_identity_docs_from_test() -> None:
    documents = load_country_documents(DEFAULT_DATA_PATH, include_context_terms=False)
    train_docs, test_docs = create_train_test_split(documents, test_size=0.2, random_seed=123)
    assert train_docs
    assert test_docs
    assert all(document.source_field not in {"country_name", "country_name_iso", "official_name", "native_name", "iso2", "iso3", "capital"} for document in test_docs)


def test_config_yaml_loads_project_defaults() -> None:
    config = load_model_config("config.yaml")
    assert config.include_context_terms is False
    assert config.base_bandwidth_km > 0
    assert config.scop_top_bigrams > 0
    assert str(config.data_path).replace("\\", "/").endswith("data/kde_country_geo_keywords/kde_country_geo_keywords_2026.csv")
    assert config.weak_label_confidence["city_keywords"] == 0.92
    assert config.entity_prior_weights["city"] > config.entity_prior_weights["cultural_context"]
    assert "near" in config.stopwords
    assert config.smoothing_epsilon > 0.0
    assert config.bandwidth_scaling in {"linear", "exponential"}
    assert config.prediction_combination in {"sum", "product"}
    assert config.scop_selection_mode in {"top_k", "monte_carlo"}
    assert config.use_osm_features is True
    assert config.osm_cache_path.name == "osm_features.csv"
    assert config.query_type_weights["landmark"]["exact"] > config.query_type_weights["food"]["exact"]


def test_simple_yaml_parser_supports_nested_query_weights() -> None:
    parsed = _parse_simple_yaml(
        """
query_type_weights:
  landmark:
    exact: 1.85
    kde: 0.85
weak_label_confidence:
  osm_landmark: 0.93
"""
    )
    assert parsed["query_type_weights"]["landmark"]["exact"] == 1.85
    assert parsed["weak_label_confidence"]["osm_landmark"] == 0.93


def test_product_prediction_formula_is_available() -> None:
    config = load_model_config("config.yaml")
    product_config = type(config)(
        **{
            **config.__dict__,
            "max_geonames_rows": 5000,
            "scop_top_bigrams": 5,
            "prediction_combination": "product",
            "smoothing_epsilon": 0.001,
        }
    )
    model = train_lockde_model(config=product_config)
    result = predict_location("walking around Paris and Eiffel Tower", model)
    assert model.metadata["prediction_combination"] == "product"
    assert math.isclose(sum(result.cell_scores.values()), 1.0)
    assert result.predicted_cell.label == "France"


def test_geonames_documents_are_loaded_from_data_folder() -> None:
    config = load_model_config("config.yaml")
    config = type(config)(**{**config.__dict__, "max_geonames_rows": 5000, "max_cities_per_country": 3, "max_landmarks_per_country": 3})
    documents = load_training_documents(config)
    assert any(document.source_field.startswith("geonames_") for document in documents)


def test_osm_cache_documents_and_entity_prediction(tmp_path) -> None:
    config = load_model_config("config.yaml")
    osm_cache = tmp_path / "osm_features.csv"
    write_osm_feature_cache(
        [
            {
                "osm_id": "node/1",
                "osm_type": "node",
                "source_field": "osm_landmark",
                "entity_type": "landmark",
                "name": "Tiny Test Tower",
                "name_en": "Tiny Test Tower",
                "alt_name": "Test Tower",
                "official_name": "",
                "short_name": "",
                "lat": 48.8584,
                "lng": 2.2945,
                "country_code": "FR",
                "tag_key": "tourism",
                "tag_value": "attraction",
            }
        ],
        osm_cache,
    )
    small_config = type(config)(
        **{
            **config.__dict__,
            "osm_cache_path": osm_cache,
            "max_geonames_rows": 5000,
            "max_osm_rows": 10,
            "max_osm_features_per_country": 10,
            "scop_top_bigrams": 5,
        }
    )
    country_grid = build_grid(load_country_documents(DEFAULT_DATA_PATH, include_context_terms=False, config=small_config))
    osm_documents = load_osm_documents(small_config, country_grid)
    assert osm_documents
    assert osm_documents[0].source_field == "osm_landmark"
    model = train_lockde_model(config=small_config)
    result = predict_location("photos near Tiny Test Tower", model)
    assert result.query_type == "landmark"
    assert result.predicted_entity == "tiny test tower"
    assert result.predicted_entity_type == "landmark"
    assert result.predicted_entity_lat == 48.8584
    assert result.predicted_cell.cell_id == "FR"


def test_query_router_detects_food_weather_and_landmark() -> None:
    config = load_model_config("config.yaml")
    model = train_lockde_model(config=type(config)(**{**config.__dict__, "max_geonames_rows": 5000, "scop_top_bigrams": 5}))
    assert detect_query_type("rain weather today", model) == "weather"
    assert detect_query_type("coffee dinner near town", model) == "food"
    assert detect_query_type("photos near Eiffel Tower", model) == "landmark"


def test_synthetic_tweets_are_grouped_by_query_type() -> None:
    config = load_model_config("config.yaml")
    documents = load_training_documents(type(config)(**{**config.__dict__, "max_geonames_rows": 5000}))
    tweets = generate_synthetic_tweets(documents, max_per_type=5)
    assert tweets
    assert {tweet.query_type for tweet in tweets} & {"city", "landmark", "food", "weather"}
    model = train_lockde_model(config=type(config)(**{**config.__dict__, "max_geonames_rows": 5000, "scop_top_bigrams": 5}))
    metrics = evaluate_synthetic_tweets(model, tweets)
    assert "overall" in metrics


def test_predict_batch_frame_reports_errors_and_metrics() -> None:
    model = train_lockde_model(DEFAULT_DATA_PATH, scop_top_bigrams=5)
    frame = pd.DataFrame(
        [
            {"text": "coffee near Eiffel Tower", "lat": 48.8584, "lng": 2.2945, "cell_id": "FR"},
            {"text": "", "lat": "", "lng": "", "cell_id": ""},
        ]
    )
    results = predict_batch_frame(
        frame,
        model,
        text_column="text",
        actual_lat_column="lat",
        actual_lng_column="lng",
        cell_column="cell_id",
    )
    assert list(results["status"]) == ["ok", "empty_text"]
    assert results.loc[0, "predicted_cell"] == "FR"
    assert bool(results.loc[0, "cell_correct"]) is True
    assert results.loc[0, "centroid_error_km"] >= 0
