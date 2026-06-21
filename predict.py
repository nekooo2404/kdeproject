from __future__ import annotations

"""CLI dự đoán vị trí tweet bằng model LocKDE + IGR đã train.

File này chỉ làm nhiệm vụ input/output:
- đọc tweet text từ command line,
- load model đã train nếu artifact còn tương thích,
- fallback train nhanh từ CSV khi chưa có model hoặc model cũ,
- in JSON gồm cell, tọa độ, hierarchy, extrapolation và term đóng góp.
"""

import argparse
import json
import pickle
from pathlib import Path

from utils import DEFAULT_DATA_PATH, MODEL_SCHEMA_VERSION, config_hash, load_model_config, predict_location, top_cells, train_lockde_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a tweet location with LocKDE + IGR.")
    parser.add_argument("text", help="Tweet text without geotag.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/model.pkl"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--top", type=int, default=5)
    return parser.parse_args()


def load_or_train_model(model_path: Path, config_path: Path, data_path: Path):
    config = load_model_config(config_path)
    config = type(config)(**{**config.__dict__, "data_path": data_path})
    # Model pickle cũ có thể thiếu field mới như context_vector_dim.
    # Khi đó train lại từ CSV để tránh crash do schema dataclass đã thay đổi.
    if model_path.exists():
        with model_path.open("rb") as handle:
            model = pickle.load(handle)
        metadata = getattr(model, "metadata", {})
        if (
            hasattr(model, "context_vector_dim")
            and hasattr(model, "base_bandwidth_km")
            and hasattr(model, "entity_index")
            and hasattr(model, "query_type_weights")
            and metadata.get("schema_version") == MODEL_SCHEMA_VERSION
            and metadata.get("config_hash") == config_hash(config)
        ):
            return model
    return train_lockde_model(config=config)


def main() -> None:
    args = parse_args()
    model = load_or_train_model(args.model, args.config, args.data)
    result = predict_location(args.text, model)
    # Payload giữ đủ cả output cuối cùng và các tín hiệu giải thích:
    # hierarchy, tọa độ extrapolated và trọng số hybrid của từng term.
    payload = {
        "predicted_cell": result.predicted_cell.cell_id,
        "predicted_label": result.predicted_cell.label,
        "lat": result.predicted_lat,
        "lng": result.predicted_lng,
        "extrapolated_lat": result.extrapolated_lat,
        "extrapolated_lng": result.extrapolated_lng,
        "region": result.predicted_region,
        "subregion": result.predicted_subregion,
        "score": result.score,
        "query_type": result.query_type,
        "predicted_entity": result.predicted_entity,
        "predicted_entity_type": result.predicted_entity_type,
        "predicted_entity_lat": result.predicted_entity_lat,
        "predicted_entity_lng": result.predicted_entity_lng,
        "predicted_entity_score": result.predicted_entity_score,
        "prediction_combination": getattr(model, "prediction_combination", "sum"),
        "bandwidth_scaling": getattr(model, "bandwidth_scaling", "linear"),
        "smoothing_epsilon": getattr(model, "smoothing_epsilon", 0.0),
        "matched_terms": result.matched_terms,
        "exact_phrase_terms": result.exact_phrase_terms,
        "top_cells": [
            {"cell": cell.cell_id, "label": cell.label, "lat": cell.lat, "lng": cell.lng, "score": score}
            for cell, score in top_cells(result, model, args.top)
        ],
        "contributing_terms": [
            {
                "term": item.term,
                "type": item.term_type,
                "igr": item.igr,
                "hybrid_weight": item.hybrid_weight,
                "weak_label_confidence": item.weak_label_confidence,
                "entity_type": item.entity_type,
                "context_similarity": item.context_similarity,
                "ner_bonus": item.ner_bonus,
                "exact_phrase_score": item.exact_phrase_score,
                "bandwidth": item.bandwidth,
                "p_t_cell": item.probability_at_prediction,
            }
            for item in result.contributions[: args.top]
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
