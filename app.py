from __future__ import annotations


import base64
import math
import pickle
from dataclasses import fields, is_dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
import folium
from folium.plugins import HeatMap

import utils as lockde_utils
from utils import (
    DEFAULT_DATA_PATH,
    MODEL_SCHEMA_VERSION,
    compare_unigram_only_with_scop,
    evaluate_documents,
    load_model_config,
    ModelConfig,
    config_hash,
    create_train_test_split,
    load_training_documents,
    predict_location,
    top_cells,
    train_with_holdout,
)


st.set_page_config(page_title="LocKDE + IGR Tweet Location", layout="wide")


def config_value(config: ModelConfig, name: str, default):
    # Streamlit có thể giữ module utils cũ trong quá trình hot-reload.
    # Dùng getattr giúp UI không crash khi config cũ thiếu field công thức mới.
    return getattr(config, name, default)


def compatible_model_config(**kwargs) -> ModelConfig:
    # Chỉ truyền các field mà ModelConfig hiện tại biết.
    # Điều này giữ app chạy được cả khi Streamlit đang dùng dataclass cũ trong cache.
    if is_dataclass(ModelConfig):
        allowed_fields = {item.name for item in fields(ModelConfig)}
        kwargs = {key: value for key, value in kwargs.items() if key in allowed_fields}
    return ModelConfig(**kwargs)


@st.cache_resource(show_spinner=False, hash_funcs={ModelConfig: repr})
def cached_model(config: ModelConfig, include_bigrams: bool):
    # Cache model để Streamlit không train lại sau mỗi lần tương tác widget.
    documents = load_training_documents(config)
    train_docs, test_docs = create_train_test_split(documents, config.test_size, config.random_seed)
    artifact = Path("models") / f"model_{config_hash(config)}.pkl"
    if artifact.exists():
        try:
            with artifact.open("rb") as handle:
                model = pickle.load(handle)
        except Exception:
            model = None
        metadata = getattr(model, "metadata", {}) if model is not None else {}
        if (
            model is not None
            and metadata.get("schema_version") == MODEL_SCHEMA_VERSION
            and metadata.get("config_hash") == config_hash(config)
        ):
            return model, train_docs, test_docs
    return train_with_holdout(config, include_bigrams=include_bigrams)


@st.cache_data(show_spinner=False, hash_funcs={ModelConfig: repr})
def cached_comparison(config: ModelConfig):
    # Comparison train hai model nên chỉ chạy khi người dùng bấm nút trong expander.
    return compare_unigram_only_with_scop(config=config)


def render_map(result, model, limit: int) -> str:
    # Folium cần HTML/JS đầy đủ; Streamlit iframe nhận data URL base64.
    # Marker đỏ là cell thắng, marker xanh là tọa độ KDE extrapolated.
    ranked_cells = top_cells(result, model, limit)
    fmap = folium.Map(location=[result.extrapolated_lat, result.extrapolated_lng], zoom_start=3, control_scale=True)
    heat_data = [[cell.lat, cell.lng, max(score, 1e-12)] for cell, score in ranked_cells]
    HeatMap(heat_data, min_opacity=0.25, radius=24, blur=18, max_zoom=4).add_to(fmap)
    for cell, score in ranked_cells[:10]:
        folium.CircleMarker(
            location=[cell.lat, cell.lng],
            radius=5 + min(18, score * 50),
            color="#0f766e",
            fill=True,
            fill_opacity=0.72,
            popup=f"{cell.label} ({cell.cell_id}) - {score:.4f}",
        ).add_to(fmap)
    folium.Marker(
        location=[result.predicted_lat, result.predicted_lng],
        tooltip=f"{result.predicted_cell.label} ({result.score:.4f})",
        icon=folium.Icon(color="red", icon="map-marker"),
    ).add_to(fmap)
    folium.Marker(
        location=[result.extrapolated_lat, result.extrapolated_lng],
        tooltip="KDE extrapolated coordinate",
        icon=folium.Icon(color="blue", icon="screenshot"),
    ).add_to(fmap)
    if result.predicted_entity and result.predicted_entity_lat is not None and result.predicted_entity_lng is not None:
        folium.Marker(
            location=[result.predicted_entity_lat, result.predicted_entity_lng],
            tooltip=f"{result.predicted_entity} ({result.predicted_entity_type})",
            icon=folium.Icon(color="green", icon="flag"),
        ).add_to(fmap)
    html = fmap.get_root().render()
    encoded = base64.b64encode(html.encode("utf-8")).decode("ascii")
    return f"data:text/html;base64,{encoded}"


def render_term_heatmap(term: str, model, limit: int) -> str:
    # Heatmap theo từng feature:
    # dùng p_t(c) đã fit bởi KDE để xem một term/bigram kéo xác suất về vùng nào.
    term_model = model.term_models[term]
    ranked = sorted(term_model.cell_probs.items(), key=lambda item: item[1], reverse=True)[:limit]
    top_cell = model.grid[ranked[0][0]]
    fmap = folium.Map(location=[top_cell.lat, top_cell.lng], zoom_start=3, control_scale=True)
    heat_data = [[model.grid[cell_id].lat, model.grid[cell_id].lng, max(score, 1e-12)] for cell_id, score in ranked]
    HeatMap(heat_data, min_opacity=0.25, radius=24, blur=18, max_zoom=4).add_to(fmap)
    for cell_id, score in ranked[:10]:
        cell = model.grid[cell_id]
        folium.CircleMarker(
            location=[cell.lat, cell.lng],
            radius=5 + min(16, score * 60),
            color="#7c3aed",
            fill=True,
            fill_opacity=0.72,
            popup=f"{term}: {cell.label} ({score:.4f})",
        ).add_to(fmap)
    html = fmap.get_root().render()
    encoded = base64.b64encode(html.encode("utf-8")).decode("ascii")
    return f"data:text/html;base64,{encoded}"


def contribution_frame(result) -> pd.DataFrame:
    # Bảng này giải thích vì sao từng term đóng góp vào dự đoán:
    # IGR, weak label confidence, entity bonus, context similarity và h_IGR.
    rows = [
        {
            "term": item.term,
            "type": item.term_type,
            "entity": item.entity_type,
            "igr": item.igr,
            "weak_conf": item.weak_label_confidence,
            "context_sim": item.context_similarity,
            "ner_bonus": item.ner_bonus,
            "hybrid_weight": item.hybrid_weight,
            "exact_phrase_score": item.exact_phrase_score,
            "h_igr": item.bandwidth,
            "p_t(c*)": item.probability_at_prediction,
            "weighted": item.weight * item.probability_at_prediction,
        }
        for item in result.contributions
    ]
    return pd.DataFrame(rows)


def scop_bigram_frame(model, limit: int = 50) -> pd.DataFrame:
    # Bảng SCoP: top_k dùng Ripley's K cao nhất; monte_carlo dùng confidence band.
    rows = []
    for term, term_model in model.term_models.items():
        if not term_model.selected_by_scop:
            continue
        rows.append(
            {
                "bigram": term,
                "ripley_k": term_model.ripley_k,
                "n_docs": term_model.n_docs,
                "igr": term_model.information_gain_ratio,
                "h_igr": term_model.bandwidth,
                "entity": term_model.entity_type,
                "weak_conf": term_model.weak_label_confidence,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["ripley_k", "igr"], ascending=[False, False]).head(limit)


def batch_metric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    # Tổng hợp metric batch upload nếu CSV có geotag/cell thật.
    rows = [{"metric": "evaluated_rows", "value": float((frame["status"] == "ok").sum())}]
    if "centroid_error_km" in frame.columns:
        errors = pd.to_numeric(frame["centroid_error_km"], errors="coerce").dropna()
        extrapolated = pd.to_numeric(frame.get("extrapolated_error_km"), errors="coerce").dropna()
        if not errors.empty:
            rows.extend(
                [
                    {"metric": "median_centroid_error_km", "value": float(errors.median())},
                    {"metric": "acc_at_500km", "value": float((errors <= 500.0).mean())},
                ]
            )
        if not extrapolated.empty:
            rows.extend(
                [
                    {"metric": "median_extrapolated_error_km", "value": float(extrapolated.median())},
                    {"metric": "extrapolated_acc_at_500km", "value": float((extrapolated <= 500.0).mean())},
                ]
            )
    if "cell_correct" in frame.columns:
        correctness = frame["cell_correct"].dropna()
        if not correctness.empty:
            rows.append({"metric": "cell_accuracy", "value": float(correctness.mean())})
    return pd.DataFrame(rows)


def safe_float(value) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def is_valid_coordinate(lat: float | None, lng: float | None) -> bool:
    return lat is not None and lng is not None and -90 <= lat <= 90 and -180 <= lng <= 180


def predict_batch_frame_ui(
    frame: pd.DataFrame,
    model,
    text_column: str,
    actual_lat_column: str | None,
    actual_lng_column: str | None,
    cell_column: str | None,
    max_rows: int,
) -> pd.DataFrame:
    # Ưu tiên helper trong utils. Fallback local giúp Streamlit không crash nếu module cache cũ thiếu helper.
    helper = getattr(lockde_utils, "predict_batch_frame", None)
    if callable(helper):
        return helper(
            frame,
            model,
            text_column=text_column,
            actual_lat_column=actual_lat_column,
            actual_lng_column=actual_lng_column,
            cell_column=cell_column,
            max_rows=max_rows,
        )

    if text_column not in frame.columns:
        raise ValueError(f"Text column '{text_column}' was not found in uploaded data")
    rows: list[dict[str, object]] = []
    for row_index, row in frame.head(max(0, max_rows)).iterrows():
        text = str(row.get(text_column, "")).strip()
        output: dict[str, object] = {"row": int(row_index), "text": text, "status": "ok"}
        if not text:
            output["status"] = "empty_text"
            rows.append(output)
            continue
        try:
            result = predict_location(text, model)
        except ValueError as exc:
            output["status"] = str(exc)
            rows.append(output)
            continue

        output.update(
            {
                "predicted_cell": result.predicted_cell.cell_id,
                "predicted_label": result.predicted_cell.label,
                "predicted_lat": result.predicted_lat,
                "predicted_lng": result.predicted_lng,
                "extrapolated_lat": result.extrapolated_lat,
                "extrapolated_lng": result.extrapolated_lng,
                "region": result.predicted_region,
                "subregion": result.predicted_subregion,
                "score": result.score,
                "matched_terms": ", ".join(result.matched_terms),
                "exact_phrase_terms": ", ".join(result.exact_phrase_terms),
            }
        )
        actual_lat = safe_float(row.get(actual_lat_column)) if actual_lat_column else None
        actual_lng = safe_float(row.get(actual_lng_column)) if actual_lng_column else None
        if is_valid_coordinate(actual_lat, actual_lng):
            output["actual_lat"] = actual_lat
            output["actual_lng"] = actual_lng
            output["centroid_error_km"] = lockde_utils.haversine_km(
                actual_lat,
                actual_lng,
                result.predicted_lat,
                result.predicted_lng,
            )
            output["extrapolated_error_km"] = lockde_utils.haversine_km(
                actual_lat,
                actual_lng,
                result.extrapolated_lat,
                result.extrapolated_lng,
            )
        if cell_column and cell_column in frame.columns:
            actual_cell = str(row.get(cell_column, "")).strip().upper()
            if actual_cell:
                output["actual_cell"] = actual_cell
                output["cell_correct"] = actual_cell == result.predicted_cell.cell_id
        rows.append(output)
    return pd.DataFrame(rows)


with st.sidebar:
    # Các slider này điều khiển trực tiếp công thức bandwidth và SCoP simplified.
    base_config = load_model_config("config.yaml")
    base_lambda_value = config_value(base_config, "lambda_value", 0.10)
    base_scop_delta_km = config_value(base_config, "scop_delta_km", 750.0)
    base_scop_top_bigrams = config_value(base_config, "scop_top_bigrams", 25)
    base_scop_min_docs = config_value(base_config, "scop_min_bigram_docs", 2)
    base_base_bandwidth_km = config_value(base_config, "base_bandwidth_km", 1500.0)
    base_bandwidth_scaling = config_value(base_config, "bandwidth_scaling", "linear")
    base_bandwidth_alpha = config_value(base_config, "bandwidth_alpha", 1.5)
    base_smoothing_epsilon = config_value(base_config, "smoothing_epsilon", 0.001)
    base_prediction_combination = config_value(base_config, "prediction_combination", "sum")
    base_scop_selection_mode = config_value(base_config, "scop_selection_mode", "top_k")
    base_scop_monte_carlo_samples = config_value(base_config, "scop_monte_carlo_samples", 99)
    base_test_size = config_value(base_config, "test_size", 0.20)
    base_include_context_terms = config_value(base_config, "include_context_terms", False)
    data_path = st.text_input("CSV data", value=str(DEFAULT_DATA_PATH))
    lambda_value = st.slider("lambda", min_value=0.01, max_value=0.50, value=base_lambda_value, step=0.01)
    scop_delta = st.slider("SCoP delta km", min_value=100.0, max_value=2500.0, value=base_scop_delta_km, step=50.0)
    scop_top_bigrams = st.slider("Top spatial bigrams", min_value=0, max_value=500, value=base_scop_top_bigrams, step=25)
    scop_min_docs = st.slider("Min bigram docs", min_value=2, max_value=20, value=base_scop_min_docs, step=1)
    base_bandwidth_km = st.slider("Base bandwidth km", min_value=100.0, max_value=5000.0, value=base_base_bandwidth_km, step=100.0)
    bandwidth_scaling = st.selectbox("Bandwidth formula", ["linear", "exponential"], index=0 if base_bandwidth_scaling == "linear" else 1)
    bandwidth_alpha = st.slider("Bandwidth alpha", min_value=0.1, max_value=5.0, value=base_bandwidth_alpha, step=0.1)
    smoothing_epsilon = st.number_input("Smoothing epsilon", min_value=0.0, max_value=0.1, value=base_smoothing_epsilon, step=0.001, format="%.4f")
    prediction_combination = st.selectbox(
        "Prediction formula",
        ["sum", "product"],
        index=0 if base_prediction_combination == "sum" else 1,
    )
    scop_selection_mode = st.selectbox(
        "SCoP selection",
        ["top_k", "monte_carlo"],
        index=0 if base_scop_selection_mode == "top_k" else 1,
    )
    scop_monte_carlo_samples = st.slider(
        "SCoP MC samples",
        min_value=9,
        max_value=499,
        value=base_scop_monte_carlo_samples,
        step=10,
    )
    test_size = st.slider("Holdout test size", min_value=0.05, max_value=0.50, value=base_test_size, step=0.05)
    no_context_leakage = st.checkbox("No context leakage", value=not base_include_context_terms)
    heat_limit = st.slider("Map cells", min_value=10, max_value=100, value=35, step=5)
    batch_limit = st.slider("Batch rows", min_value=10, max_value=1000, value=250, step=10)

runtime_config = compatible_model_config(
    data_path=Path(data_path),
    geonames_path=config_value(base_config, "geonames_path", Path("data/allCountries.txt")),
    geonames_cache_path=config_value(base_config, "geonames_cache_path", Path("data/geonames_features.csv")),
    osm_cache_path=config_value(base_config, "osm_cache_path", Path("data/osm_features.csv")),
    tweets_test_path=config_value(base_config, "tweets_test_path", Path("data/tweets_test.csv")),
    max_geonames_rows=config_value(base_config, "max_geonames_rows", 120000),
    min_city_population=config_value(base_config, "min_city_population", 50000),
    max_cities_per_country=config_value(base_config, "max_cities_per_country", 25),
    max_landmarks_per_country=config_value(base_config, "max_landmarks_per_country", 20),
    use_osm_features=config_value(base_config, "use_osm_features", True),
    max_osm_rows=config_value(base_config, "max_osm_rows", 200000),
    max_osm_features_per_country=config_value(base_config, "max_osm_features_per_country", 500),
    lambda_value=lambda_value,
    scop_delta_km=scop_delta,
    scop_top_bigrams=scop_top_bigrams,
    scop_min_bigram_docs=scop_min_docs,
    base_bandwidth_km=base_bandwidth_km,
    include_context_terms=not no_context_leakage,
    test_size=test_size,
    random_seed=config_value(base_config, "random_seed", 42),
    context_vector_dim=config_value(base_config, "context_vector_dim", 64),
    contextual_weight=config_value(base_config, "contextual_weight", 0.25),
    ner_weight=config_value(base_config, "ner_weight", 0.20),
    common_term_penalty=config_value(base_config, "common_term_penalty", 0.15),
    exact_phrase_boost=config_value(base_config, "exact_phrase_boost", 3.0),
    smoothing_epsilon=smoothing_epsilon,
    bandwidth_scaling=bandwidth_scaling,
    bandwidth_alpha=bandwidth_alpha,
    prediction_combination=prediction_combination,
    scop_selection_mode=scop_selection_mode,
    scop_monte_carlo_samples=scop_monte_carlo_samples,
    scop_confidence=config_value(base_config, "scop_confidence", 0.95),
    embedding_backend=config_value(base_config, "embedding_backend", "hashed"),
    embedding_model=config_value(base_config, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    ner_backend=config_value(base_config, "ner_backend", "gazetteer"),
    spacy_model=config_value(base_config, "spacy_model", "en_core_web_sm"),
    weak_label_confidence=config_value(base_config, "weak_label_confidence", {}),
    entity_prior_weights=config_value(base_config, "entity_prior_weights", {}),
    query_type_weights=config_value(base_config, "query_type_weights", {}),
    stopwords=config_value(base_config, "stopwords", frozenset()),
)

st.title("LocKDE + IGR Tweet Location")
st.caption("Kernel density by term, Information Gain Ratio bandwidth, SCoP-filtered bigrams, and Folium map output.")

with st.spinner("Loading LocKDE + IGR model from artifact or training data..."):
    # Ưu tiên artifact cùng config/schema; nếu không khớp thì train lại từ CSV.
    model, train_docs, test_docs = cached_model(runtime_config, include_bigrams=True)

left, right = st.columns([0.55, 0.45], vertical_alignment="top")
with left:
    tweet_text = st.text_area(
        "Tweet text",
        value="coffee near Eiffel Tower and Paris old town",
        height=110,
    )
    run_prediction = st.button("Predict", type="primary", width="stretch")

with right:
    metrics = model.metadata
    st.metric("Training documents", f"{metrics['documents']:.0f}")
    st.metric("Grid cells C", f"{metrics['cells']:.0f}")
    st.metric("KDE terms", f"{metrics['terms']:.0f}")
    st.metric("Candidate bigrams", f"{metrics['candidate_bigrams']:.0f}")
    st.metric("Top SCoP bigrams", f"{metrics['selected_bigrams']:.0f}")
    st.metric("Train/Test", f"{len(train_docs)}/{len(test_docs)}")
    st.caption(
        f"GeoNames docs: {int(metrics.get('geonames_documents', 0))} | "
        f"OSM docs: {int(metrics.get('osm_documents', 0))}"
    )
    st.caption(
        "Formula: "
        f"{metrics.get('prediction_combination', 'sum')} combination | "
        f"{metrics.get('bandwidth_scaling', 'linear')} bandwidth | "
        f"epsilon={float(metrics.get('smoothing_epsilon', 0.0)):.4f} | "
        f"SCoP={metrics.get('scop_selection_mode', 'top_k')}"
    )

if run_prediction:
    try:
        result = predict_location(tweet_text, model)
    except ValueError as exc:
        st.error(str(exc))
    else:
        # Kết quả hiển thị theo 3 tầng: country cell, region/subregion, tọa độ extrapolated.
        top = top_cells(result, model, 10)
        summary_cols = st.columns(5)
        summary_cols[0].metric("Predicted cell", result.predicted_cell.cell_id)
        summary_cols[1].metric("Location", result.predicted_cell.label)
        summary_cols[2].metric("Region", result.predicted_region or "-")
        summary_cols[3].metric("Score", f"{result.score:.4f}")
        summary_cols[4].metric("Matched terms", len(result.matched_terms))
        if result.predicted_entity:
            st.caption(
                f"Predicted entity: {result.predicted_entity} "
                f"({result.predicted_entity_type}) "
                f"@ {result.predicted_entity_lat:.4f}, {result.predicted_entity_lng:.4f} "
                f"| Query type: {result.query_type}"
            )
        else:
            st.caption(f"Query type: {result.query_type}")
        st.caption(
            "Extrapolated coordinate: "
            f"{result.extrapolated_lat:.4f}, {result.extrapolated_lng:.4f} "
            f"| Subregion: {result.predicted_subregion or '-'} "
            f"| Exact phrases: {', '.join(result.exact_phrase_terms) if result.exact_phrase_terms else '-'}"
        )
        st.caption(
            "p(c|x): "
            f"{getattr(model, 'prediction_combination', 'sum')} over feature KDE probabilities, "
            f"h_IGR: {getattr(model, 'bandwidth_scaling', 'linear')}, "
            f"smoothing epsilon={float(getattr(model, 'smoothing_epsilon', 0.0)):.4f}"
        )

        map_col, table_col = st.columns([0.62, 0.38], vertical_alignment="top")
        with map_col:
            st.iframe(render_map(result, model, heat_limit), height=620, width="stretch")
        with table_col:
            st.subheader("Top cells")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "cell": cell.cell_id,
                            "label": cell.label,
                            "region": cell.region,
                            "subregion": cell.subregion,
                            "lat": cell.lat,
                            "lng": cell.lng,
                            "score": score,
                        }
                        for cell, score in top
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.subheader("Contributing terms")
            st.dataframe(contribution_frame(result), hide_index=True, width="stretch")

        feature_terms = [item.term for item in result.contributions if item.term in model.term_models]
        if feature_terms:
            st.subheader("Feature KDE heatmap")
            selected_term = st.selectbox("Feature", options=feature_terms, index=0)
            st.iframe(render_term_heatmap(selected_term, model, heat_limit), height=520, width="stretch")

with st.expander("Batch CSV prediction"):
    uploaded_file = st.file_uploader("Upload tweet CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            uploaded_frame = pd.read_csv(uploaded_file).fillna("")
        except Exception as exc:
            st.error(f"Cannot read CSV: {exc}")
        else:
            columns = list(uploaded_frame.columns)
            default_text_index = columns.index("text") if "text" in columns else 0
            text_column = st.selectbox("Text column", columns, index=default_text_index)
            optional_columns = ["-"] + columns
            lat_column = st.selectbox("Actual latitude column", optional_columns, index=optional_columns.index("lat") if "lat" in columns else 0)
            lng_column = st.selectbox("Actual longitude column", optional_columns, index=optional_columns.index("lng") if "lng" in columns else 0)
            cell_column = st.selectbox("Actual cell column", optional_columns, index=optional_columns.index("cell_id") if "cell_id" in columns else 0)
            if st.button("Run batch prediction", width="stretch"):
                batch_results = predict_batch_frame_ui(
                    uploaded_frame,
                    model,
                    text_column=text_column,
                    actual_lat_column=None if lat_column == "-" else lat_column,
                    actual_lng_column=None if lng_column == "-" else lng_column,
                    cell_column=None if cell_column == "-" else cell_column,
                    max_rows=batch_limit,
                )
                st.subheader("Batch metrics")
                st.dataframe(batch_metric_frame(batch_results), hide_index=True, width="stretch")
                st.subheader("Batch predictions")
                st.dataframe(batch_results, hide_index=True, width="stretch")

with st.expander("Selected SCoP bigrams"):
    st.dataframe(scop_bigram_frame(model), hide_index=True, width="stretch")

with st.expander("Evaluation on training keyword documents"):
    # Evaluation có thể tốn thời gian nên không tự chạy khi app render.
    if st.button("Run evaluation", width="stretch"):
        evaluation = evaluate_documents(model, test_docs)
        st.json(evaluation)

with st.expander("Compare unigram-only LocKDE vs SCoP bigrams"):
    # So sánh baseline unigram-only với model có top spatial bigrams.
    if st.button("Run comparison", width="stretch"):
        comparison = cached_comparison(runtime_config)
        st.json(comparison)
