from __future__ import annotations

"""Lõi thuật toán LocKDE + IGR cho dự đoán vị trí tweet.

File này chứa toàn bộ logic không phụ thuộc UI:
- đọc dataset country keyword thành pseudo geotagged documents,
- tính IG/IGR và bandwidth h_IGR,
- fit weighted KDE theo term,
- chọn top spatial bigrams bằng SCoP simplified,
- dự đoán country cell, hierarchy và tọa độ extrapolated,
- tính metric đánh giá MED/Accuracy/Acc@n.
"""

import math
import json
import random
import re
import unicodedata
from hashlib import blake2b
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
EARTH_SURFACE_AREA_KM2 = 4.0 * math.pi * EARTH_RADIUS_KM**2
MODEL_SCHEMA_VERSION = "2026-06-04.1"
DEFAULT_DATA_PATH = Path("data/kde_country_geo_keywords/kde_country_geo_keywords_2026.csv")
DEFAULT_GEONAMES_PATH = Path("data/allCountries.txt")
DEFAULT_GEONAMES_CACHE_PATH = Path("data/geonames_features.csv")
DEFAULT_OSM_CACHE_PATH = Path("data/osm_features.csv")
DEFAULT_TWEETS_TEST_PATH = Path("data/tweets_test.csv")
DEFAULT_MAX_GEONAMES_ROWS = 120000
DEFAULT_MIN_CITY_POPULATION = 50000
DEFAULT_MAX_CITIES_PER_COUNTRY = 25
DEFAULT_MAX_LANDMARKS_PER_COUNTRY = 20
DEFAULT_USE_OSM_FEATURES = True
DEFAULT_MAX_OSM_ROWS = 200000
DEFAULT_MAX_OSM_FEATURES_PER_COUNTRY = 500
LANDMARK_FEATURE_CODES = {
    "AIRP",
    "BDG",
    "BLDG",
    "CSTL",
    "EST",
    "FT",
    "HSTS",
    "MALL",
    "MNMT",
    "MSQE",
    "MSTY",
    "MUS",
    "PAL",
    "PRK",
    "PYR",
    "RUIN",
    "STDM",
    "THTR",
    "TMB",
    "TOWR",
    "ZN",
    "PK",
    "MT",
    "CAPE",
    "ISL",
    "LK",
    "FLLS",
}
DEFAULT_LAMBDA = 0.10
DEFAULT_SCOP_DELTA_KM = 750.0
DEFAULT_SCOP_TOP_BIGRAMS = 200
DEFAULT_SCOP_MIN_BIGRAM_DOCS = 2
DEFAULT_BASE_BANDWIDTH_KM = 1500.0
CONTEXT_VECTOR_DIM = 64
DEFAULT_CONTEXTUAL_WEIGHT = 0.25
DEFAULT_NER_WEIGHT = 0.20
DEFAULT_COMMON_TERM_PENALTY = 0.15
DEFAULT_EXACT_PHRASE_BOOST = 3.0
DEFAULT_SMOOTHING_EPSILON = 0.001
DEFAULT_BANDWIDTH_SCALING = "linear"
DEFAULT_BANDWIDTH_ALPHA = 1.5
DEFAULT_PREDICTION_COMBINATION = "sum"
DEFAULT_SCOP_SELECTION_MODE = "top_k"
DEFAULT_SCOP_MONTE_CARLO_SAMPLES = 99
DEFAULT_SCOP_CONFIDENCE = 0.95
DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_SEED = 42
DEFAULT_INCLUDE_CONTEXT_TERMS = False
DEFAULT_EMBEDDING_BACKEND = "hashed"
DEFAULT_NER_BACKEND = "gazetteer"
MIN_TERM_LENGTH = 2

ENTITY_PRIOR_WEIGHTS = {
    "country": 1.35,
    "country_code": 1.20,
    "city": 1.80,
    "capital": 1.90,
    "landmark": 1.75,
    "admin_area": 1.45,
    "region": 1.10,
    "subregion": 1.15,
    "cultural_context": 0.72,
    "environment_context": 0.62,
    "country_context": 0.58,
    "context": 0.85,
}

QUERY_TYPE_WEIGHTS = {
    "city": {"exact": 1.65, "kde": 0.90, "city": 1.35, "landmark": 1.15, "admin_area": 1.05},
    "landmark": {"exact": 1.85, "kde": 0.85, "city": 1.05, "landmark": 1.45, "admin_area": 1.05},
    "admin_area": {"exact": 1.45, "kde": 0.95, "city": 1.05, "landmark": 1.05, "admin_area": 1.30},
    "food": {"exact": 0.85, "kde": 1.15, "cultural_context": 1.30},
    "weather": {"exact": 0.75, "kde": 1.20, "environment_context": 1.35},
    "country": {"exact": 1.10, "kde": 1.05, "country": 1.25, "country_code": 1.15},
    "general": {"exact": 1.00, "kde": 1.00},
}

# Các field CSV được đưa vào tập term. Một số field là label mạnh
# như country/capital, một số là weak label như food/weather/context.
KEYWORD_FIELDS = (
    "country_name",
    "country_name_iso",
    "official_name",
    "native_name",
    "iso2",
    "iso3",
    "capital",
    "region",
    "subregion",
    "currencies",
    "languages",
    "city_keywords",
    "admin_area_keywords",
    "food_specialty_keywords",
    "landmark_keywords",
    "weather_profile",
    "weather_keywords",
    "all_kde_keywords",
    "all_kde_keywords_ascii",
)

# Semi-supervised / weak labels:
# confidence thấp hơn cho field mơ hồ giúp model ít phụ thuộc vào geotag "giả".
WEAK_LABEL_CONFIDENCE = {
    "country_name": 1.00,
    "country_name_iso": 1.00,
    "official_name": 0.98,
    "native_name": 0.95,
    "iso2": 1.00,
    "iso3": 1.00,
    "capital": 0.98,
    "city_keywords": 0.92,
    "admin_area_keywords": 0.86,
    "landmark_keywords": 0.82,
    "food_specialty_keywords": 0.62,
    "weather_profile": 0.54,
    "weather_keywords": 0.54,
    "region": 0.50,
    "subregion": 0.58,
    "currencies": 0.42,
    "languages": 0.38,
    "geonames_city": 0.94,
    "geonames_landmark": 0.78,
    "osm_city": 0.95,
    "osm_landmark": 0.93,
    "osm_admin_area": 0.90,
    "osm_station": 0.91,
    "osm_street": 0.88,
}

# NER/gazetteer nhẹ:
# map field nguồn thành loại entity để hybrid weighting ưu tiên địa danh thật.
FIELD_ENTITY_TYPES = {
    "country_name": "country",
    "country_name_iso": "country",
    "official_name": "country",
    "native_name": "country",
    "iso2": "country_code",
    "iso3": "country_code",
    "capital": "capital",
    "city_keywords": "city",
    "admin_area_keywords": "admin_area",
    "landmark_keywords": "landmark",
    "region": "region",
    "subregion": "subregion",
    "food_specialty_keywords": "cultural_context",
    "weather_profile": "environment_context",
    "weather_keywords": "environment_context",
    "currencies": "country_context",
    "languages": "country_context",
    "geonames_city": "city",
    "geonames_landmark": "landmark",
    "osm_city": "city",
    "osm_landmark": "landmark",
    "osm_admin_area": "admin_area",
    "osm_station": "landmark",
    "osm_street": "admin_area",
}

NAMED_ENTITY_TYPES = {"country", "country_code", "city", "capital", "admin_area", "landmark", "region", "subregion"}
IDENTITY_SOURCE_FIELDS = {"country_name", "country_name_iso", "official_name", "native_name", "iso2", "iso3", "capital"}
COMMON_CONTEXT_TERMS = {
    "a",
    "an",
    "and",
    "around",
    "at",
    "by",
    "for",
    "from",
    "in",
    "near",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}
FOOD_HINT_TERMS = {"food", "dinner", "lunch", "breakfast", "restaurant", "coffee", "cafe", "eat", "eating", "dish", "meal"}
WEATHER_HINT_TERMS = {"weather", "rain", "sunny", "storm", "snow", "wind", "humid", "forecast", "temperature", "hot", "cold"}
STATION_HINT_TERMS = {"station", "terminal", "airport", "mall", "stadium", "park", "museum", "gallery", "theatre", "university", "hospital"}

TOKEN_RE = re.compile(r"[\w]+(?:[-'][\w]+)?", flags=re.UNICODE)


@dataclass(frozen=True)
class ModelConfig:
    """Cấu hình train/evaluate đọc từ config.yaml, có default để chạy offline."""

    data_path: Path = DEFAULT_DATA_PATH
    geonames_path: Path = DEFAULT_GEONAMES_PATH
    geonames_cache_path: Path = DEFAULT_GEONAMES_CACHE_PATH
    osm_cache_path: Path = DEFAULT_OSM_CACHE_PATH
    tweets_test_path: Path = DEFAULT_TWEETS_TEST_PATH
    max_geonames_rows: int = DEFAULT_MAX_GEONAMES_ROWS
    min_city_population: int = DEFAULT_MIN_CITY_POPULATION
    max_cities_per_country: int = DEFAULT_MAX_CITIES_PER_COUNTRY
    max_landmarks_per_country: int = DEFAULT_MAX_LANDMARKS_PER_COUNTRY
    use_osm_features: bool = DEFAULT_USE_OSM_FEATURES
    max_osm_rows: int = DEFAULT_MAX_OSM_ROWS
    max_osm_features_per_country: int = DEFAULT_MAX_OSM_FEATURES_PER_COUNTRY
    lambda_value: float = DEFAULT_LAMBDA
    scop_delta_km: float = DEFAULT_SCOP_DELTA_KM
    scop_top_bigrams: int = DEFAULT_SCOP_TOP_BIGRAMS
    scop_min_bigram_docs: int = DEFAULT_SCOP_MIN_BIGRAM_DOCS
    base_bandwidth_km: float = DEFAULT_BASE_BANDWIDTH_KM
    include_context_terms: bool = DEFAULT_INCLUDE_CONTEXT_TERMS
    test_size: float = DEFAULT_TEST_SIZE
    random_seed: int = DEFAULT_RANDOM_SEED
    context_vector_dim: int = CONTEXT_VECTOR_DIM
    contextual_weight: float = DEFAULT_CONTEXTUAL_WEIGHT
    ner_weight: float = DEFAULT_NER_WEIGHT
    common_term_penalty: float = DEFAULT_COMMON_TERM_PENALTY
    exact_phrase_boost: float = DEFAULT_EXACT_PHRASE_BOOST
    smoothing_epsilon: float = DEFAULT_SMOOTHING_EPSILON
    bandwidth_scaling: str = DEFAULT_BANDWIDTH_SCALING
    bandwidth_alpha: float = DEFAULT_BANDWIDTH_ALPHA
    prediction_combination: str = DEFAULT_PREDICTION_COMBINATION
    scop_selection_mode: str = DEFAULT_SCOP_SELECTION_MODE
    scop_monte_carlo_samples: int = DEFAULT_SCOP_MONTE_CARLO_SAMPLES
    scop_confidence: float = DEFAULT_SCOP_CONFIDENCE
    embedding_backend: str = DEFAULT_EMBEDDING_BACKEND
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ner_backend: str = DEFAULT_NER_BACKEND
    spacy_model: str = "en_core_web_sm"
    weak_label_confidence: dict[str, float] = field(default_factory=lambda: dict(WEAK_LABEL_CONFIDENCE))
    entity_prior_weights: dict[str, float] = field(default_factory=lambda: dict(ENTITY_PRIOR_WEIGHTS))
    query_type_weights: dict[str, dict[str, float]] = field(default_factory=lambda: {key: dict(value) for key, value in QUERY_TYPE_WEIGHTS.items()})
    stopwords: frozenset[str] = field(default_factory=lambda: frozenset(COMMON_CONTEXT_TERMS))


def _parse_scalar_config_value(value: str) -> object:
    stripped = value.strip()
    if not stripped:
        return ""
    if stripped.lower() in {"true", "false"}:
        return stripped.lower() == "true"
    if stripped.lower() in {"null", "none"}:
        return None
    if (stripped.startswith('"') and stripped.endswith('"')) or (stripped.startswith("'") and stripped.endswith("'")):
        return stripped[1:-1]
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return stripped


def _parse_simple_yaml(text: str) -> dict[str, object]:
    """Parser YAML tối thiểu cho config.yaml của project khi PyYAML không có."""

    result: dict[str, object] = {}
    current_section: dict[str, object] | None = None
    current_subsection: dict[str, object] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" "):
            key, _, value = line.partition(":")
            key = key.strip()
            if value.strip():
                result[key] = _parse_scalar_config_value(value)
                current_section = None
            else:
                current_section = {}
                current_subsection = None
                result[key] = current_section
            continue
        if current_section is None:
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, value = line.strip().partition(":")
        if indent <= 2:
            if value.strip():
                current_section[key.strip()] = _parse_scalar_config_value(value)
                current_subsection = None
            else:
                current_subsection = {}
                current_section[key.strip()] = current_subsection
            continue
        if current_subsection is not None:
            current_subsection[key.strip()] = _parse_scalar_config_value(value)
    return result


def load_model_config(path: str | Path = "config.yaml") -> ModelConfig:
    """Đọc config.yaml; nếu thiếu file hoặc thiếu key thì dùng default an toàn."""

    config_path = Path(path)
    data: dict[str, object] = {}
    if config_path.exists():
        raw_text = config_path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            try:
                import yaml  # type: ignore

                loaded = yaml.safe_load(raw_text)
                data = loaded if isinstance(loaded, dict) else {}
            except Exception:
                data = _parse_simple_yaml(raw_text)

    weak_confidence = dict(WEAK_LABEL_CONFIDENCE)
    configured_weights = data.get("weak_label_confidence", {})
    if isinstance(configured_weights, dict):
        weak_confidence.update({str(key): float(value) for key, value in configured_weights.items()})

    entity_priors = dict(ENTITY_PRIOR_WEIGHTS)
    configured_priors = data.get("entity_prior_weights", {})
    if isinstance(configured_priors, dict):
        entity_priors.update({str(key): float(value) for key, value in configured_priors.items()})

    query_weights = {key: dict(value) for key, value in QUERY_TYPE_WEIGHTS.items()}
    configured_query_weights = data.get("query_type_weights", {})
    if isinstance(configured_query_weights, dict):
        for query_type, weights in configured_query_weights.items():
            if isinstance(weights, dict):
                current = dict(query_weights.get(str(query_type), {}))
                current.update({str(key): float(value) for key, value in weights.items()})
                query_weights[str(query_type)] = current

    configured_stopwords = data.get("stopwords", COMMON_CONTEXT_TERMS)
    if isinstance(configured_stopwords, str):
        stopwords = frozenset(split_keyword_cell(configured_stopwords))
    elif isinstance(configured_stopwords, list):
        stopwords = frozenset(canonical_text(item) for item in configured_stopwords)
    else:
        stopwords = frozenset(COMMON_CONTEXT_TERMS)

    bandwidth_scaling = str(data.get("bandwidth_scaling", DEFAULT_BANDWIDTH_SCALING)).strip().lower()
    if bandwidth_scaling not in {"linear", "exponential"}:
        bandwidth_scaling = DEFAULT_BANDWIDTH_SCALING
    prediction_combination = str(data.get("prediction_combination", DEFAULT_PREDICTION_COMBINATION)).strip().lower()
    if prediction_combination not in {"sum", "product"}:
        prediction_combination = DEFAULT_PREDICTION_COMBINATION
    scop_selection_mode = str(data.get("scop_selection_mode", DEFAULT_SCOP_SELECTION_MODE)).strip().lower()
    if scop_selection_mode not in {"top_k", "monte_carlo"}:
        scop_selection_mode = DEFAULT_SCOP_SELECTION_MODE

    return ModelConfig(
        data_path=Path(str(data.get("data_path", DEFAULT_DATA_PATH))),
        geonames_path=Path(str(data.get("geonames_path", DEFAULT_GEONAMES_PATH))),
        geonames_cache_path=Path(str(data.get("geonames_cache_path", DEFAULT_GEONAMES_CACHE_PATH))),
        osm_cache_path=Path(str(data.get("osm_cache_path", DEFAULT_OSM_CACHE_PATH))),
        tweets_test_path=Path(str(data.get("tweets_test_path", DEFAULT_TWEETS_TEST_PATH))),
        max_geonames_rows=int(data.get("max_geonames_rows", DEFAULT_MAX_GEONAMES_ROWS)),
        min_city_population=int(data.get("min_city_population", DEFAULT_MIN_CITY_POPULATION)),
        max_cities_per_country=int(data.get("max_cities_per_country", DEFAULT_MAX_CITIES_PER_COUNTRY)),
        max_landmarks_per_country=int(data.get("max_landmarks_per_country", DEFAULT_MAX_LANDMARKS_PER_COUNTRY)),
        use_osm_features=bool(data.get("use_osm_features", DEFAULT_USE_OSM_FEATURES)),
        max_osm_rows=int(data.get("max_osm_rows", DEFAULT_MAX_OSM_ROWS)),
        max_osm_features_per_country=int(data.get("max_osm_features_per_country", DEFAULT_MAX_OSM_FEATURES_PER_COUNTRY)),
        lambda_value=float(data.get("lambda_value", DEFAULT_LAMBDA)),
        scop_delta_km=float(data.get("scop_delta_km", DEFAULT_SCOP_DELTA_KM)),
        scop_top_bigrams=int(data.get("scop_top_bigrams", DEFAULT_SCOP_TOP_BIGRAMS)),
        scop_min_bigram_docs=int(data.get("scop_min_bigram_docs", DEFAULT_SCOP_MIN_BIGRAM_DOCS)),
        base_bandwidth_km=float(data.get("base_bandwidth_km", DEFAULT_BASE_BANDWIDTH_KM)),
        include_context_terms=bool(data.get("include_context_terms", DEFAULT_INCLUDE_CONTEXT_TERMS)),
        test_size=float(data.get("test_size", DEFAULT_TEST_SIZE)),
        random_seed=int(data.get("random_seed", DEFAULT_RANDOM_SEED)),
        context_vector_dim=int(data.get("context_vector_dim", CONTEXT_VECTOR_DIM)),
        contextual_weight=float(data.get("contextual_weight", DEFAULT_CONTEXTUAL_WEIGHT)),
        ner_weight=float(data.get("ner_weight", DEFAULT_NER_WEIGHT)),
        common_term_penalty=float(data.get("common_term_penalty", DEFAULT_COMMON_TERM_PENALTY)),
        exact_phrase_boost=float(data.get("exact_phrase_boost", DEFAULT_EXACT_PHRASE_BOOST)),
        smoothing_epsilon=max(0.0, float(data.get("smoothing_epsilon", DEFAULT_SMOOTHING_EPSILON))),
        bandwidth_scaling=bandwidth_scaling,
        bandwidth_alpha=float(data.get("bandwidth_alpha", DEFAULT_BANDWIDTH_ALPHA)),
        prediction_combination=prediction_combination,
        scop_selection_mode=scop_selection_mode,
        scop_monte_carlo_samples=int(data.get("scop_monte_carlo_samples", DEFAULT_SCOP_MONTE_CARLO_SAMPLES)),
        scop_confidence=min(0.999, max(0.50, float(data.get("scop_confidence", DEFAULT_SCOP_CONFIDENCE)))),
        embedding_backend=str(data.get("embedding_backend", DEFAULT_EMBEDDING_BACKEND)),
        embedding_model=str(data.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")),
        ner_backend=str(data.get("ner_backend", DEFAULT_NER_BACKEND)),
        spacy_model=str(data.get("spacy_model", "en_core_web_sm")),
        weak_label_confidence=weak_confidence,
        entity_prior_weights=entity_priors,
        query_type_weights=query_weights,
        stopwords=stopwords,
    )


def config_hash(config: ModelConfig) -> str:
    payload = {
        key: str(value) if isinstance(value, Path) else sorted(value) if isinstance(value, frozenset) else value
        for key, value in config.__dict__.items()
    }
    return blake2b(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"), digest_size=8).hexdigest()


def file_hash(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return ""
    digest = blake2b(digest_size=8)
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class GeoDocument:
    """Một pseudo tweet geotagged x=<t_x,l_x> sinh từ một keyword phrase."""

    doc_id: str
    cell_id: str
    country_name: str
    iso2: str
    region: str
    subregion: str
    source_field: str
    weak_label_confidence: float
    lat: float
    lng: float
    terms: frozenset[str]
    phrase: str = ""
    entity_type: str = ""


@dataclass(frozen=True)
class SyntheticTweet:
    """Tweet test mô phỏng theo query type, không dùng làm train."""

    query_type: str
    text: str
    cell_id: str
    label: str
    lat: float
    lng: float


@dataclass(frozen=True)
class GridCell:
    """Một ô grid C, ở demo này tương ứng một country/territory centroid."""

    cell_id: str
    label: str
    lat: float
    lng: float
    iso2: str
    region: str = ""
    subregion: str = ""


@dataclass
class ExactPhraseEntry:
    """Exact phrase prior cho city/landmark/admin phrase, độc lập với SCoP term model."""

    phrase: str
    entity_type: str
    n_docs: int
    weak_label_confidence: float
    cell_probs: dict[str, float]
    lat: float = 0.0
    lng: float = 0.0
    country_code: str = ""
    source_field: str = ""


@dataclass
class TermModel:
    """KDE + IGR model cho một unigram hoặc một SCoP-selected bigram."""

    term: str
    term_type: str
    n_docs: int
    p_t: float
    information_gain: float
    information_gain_ratio: float
    scott_bandwidth: float
    bandwidth: float
    points: np.ndarray
    sample_weights: np.ndarray
    cell_probs: dict[str, float]
    weak_label_confidence: float = 1.0
    entity_type: str = "context"
    context_vector: np.ndarray | None = None
    ripley_k: float | None = None
    selected_by_scop: bool = False


@dataclass
class PredictionContribution:
    """Tín hiệu giải thích đóng góp của một term trong lần predict."""

    term: str
    term_type: str
    weight: float
    igr: float
    bandwidth: float
    probability_at_prediction: float
    weak_label_confidence: float = 1.0
    entity_type: str = "context"
    context_similarity: float = 0.0
    ner_bonus: float = 1.0
    hybrid_weight: float = 0.0
    exact_phrase_score: float = 0.0


@dataclass
class PredictionResult:
    """Kết quả dự đoán đầy đủ: cell, hierarchy, tọa độ mềm và giải thích."""

    text: str
    matched_terms: list[str]
    predicted_cell: GridCell
    predicted_lat: float
    predicted_lng: float
    extrapolated_lat: float
    extrapolated_lng: float
    predicted_region: str
    predicted_subregion: str
    score: float
    cell_scores: dict[str, float]
    region_scores: dict[str, float] = field(default_factory=dict)
    subregion_scores: dict[str, float] = field(default_factory=dict)
    contributions: list[PredictionContribution] = field(default_factory=list)
    exact_phrase_terms: list[str] = field(default_factory=list)
    query_type: str = "general"
    predicted_entity: str = ""
    predicted_entity_type: str = ""
    predicted_entity_lat: float | None = None
    predicted_entity_lng: float | None = None
    predicted_entity_score: float = 0.0


@dataclass
class LocKDEModel:
    """Container model đã train, dùng chung cho CLI, tests và Streamlit."""

    grid: dict[str, GridCell]
    term_models: dict[str, TermModel]
    exact_phrase_index: dict[str, ExactPhraseEntry]
    entity_index: dict[str, ExactPhraseEntry]
    global_entropy: float
    lambda_value: float
    scop_delta_km: float
    scop_top_bigrams: int
    scop_min_bigram_docs: int
    base_bandwidth_km: float
    include_bigrams: bool
    context_vector_dim: int
    contextual_weight: float
    ner_weight: float
    common_term_penalty: float
    exact_phrase_boost: float
    smoothing_epsilon: float
    bandwidth_scaling: str
    bandwidth_alpha: float
    prediction_combination: str
    scop_selection_mode: str
    scop_monte_carlo_samples: int
    scop_confidence: float
    embedding_backend: str
    embedding_model: str
    ner_backend: str
    spacy_model: str
    entity_prior_weights: dict[str, float]
    query_type_weights: dict[str, dict[str, float]]
    stopwords: frozenset[str]
    metadata: dict[str, object]


def canonical_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def ascii_fold(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text)
    return folded.encode("ascii", "ignore").decode("ascii")


def _token_variants(token: str) -> set[str]:
    canonical = canonical_text(token).strip("_")
    variants = {canonical} if len(canonical) >= MIN_TERM_LENGTH else set()
    folded = canonical_text(ascii_fold(canonical)).strip("_")
    if len(folded) >= MIN_TERM_LENGTH:
        variants.add(folded)
    return variants


def tokenize(text: object) -> list[str]:
    canonical = canonical_text(text)
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(canonical):
        parts = [raw]
        if "-" in raw or "'" in raw:
            parts.extend(part for part in re.split(r"[-']+", raw) if part)
        for part in parts:
            for variant in _token_variants(part):
                tokens.append(variant)
    return tokens


def extract_unigrams_and_bigrams(text: object) -> set[str]:
    tokens = tokenize(text)
    terms = set(tokens)
    for ngram_size in range(2, min(4, len(tokens)) + 1):
        for index in range(0, len(tokens) - ngram_size + 1):
            terms.add(" ".join(tokens[index : index + ngram_size]))
    return terms


def filter_terms(terms: Iterable[str], stopwords: Iterable[str]) -> frozenset[str]:
    stopword_set = set(stopwords)
    filtered = set()
    for term in terms:
        parts = term.split()
        if term in stopword_set:
            continue
        if len(parts) == 2 and all(part in stopword_set for part in parts):
            continue
        filtered.add(term)
    return frozenset(filtered)


def stable_hash_index(term: str, dimension: int = CONTEXT_VECTOR_DIM) -> int:
    digest = blake2b(term.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dimension


def terms_to_context_vector(terms: Iterable[str], dimension: int = CONTEXT_VECTOR_DIM) -> np.ndarray:
    # Contextual embedding nhẹ, offline:
    # biểu diễn ngữ cảnh bằng hashed bag-of-terms vector L2-normalized.
    vector = np.zeros(dimension, dtype=float)
    for term in terms:
        vector[stable_hash_index(term, dimension)] += 1.0
    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector /= norm
    return vector


def text_to_context_vector(
    text: str,
    dimension: int = CONTEXT_VECTOR_DIM,
    backend: str = DEFAULT_EMBEDDING_BACKEND,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> np.ndarray:
    # Optional stronger embedding:
    # nếu sentence-transformers có sẵn và được bật trong config thì dùng vector semantic.
    # Nếu thiếu package/model, fallback hashed vector để app vẫn chạy offline.
    if backend == "sentence-transformers":
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            if not hasattr(text_to_context_vector, "_sentence_model"):
                text_to_context_vector._sentence_model = SentenceTransformer(model_name)  # type: ignore[attr-defined]
            model = text_to_context_vector._sentence_model  # type: ignore[attr-defined]
            vector = np.asarray(model.encode([text], normalize_embeddings=True)[0], dtype=float)
            return vector
        except Exception:
            pass
    return terms_to_context_vector(extract_unigrams_and_bigrams(text), dimension)


def cosine_similarity(left: np.ndarray | None, right: np.ndarray | None) -> float:
    if left is None or right is None:
        return 0.0
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0.0:
        return 0.0
    return max(0.0, min(1.0, float(np.dot(left, right) / denominator)))


def optional_named_entities(text: str, backend: str = DEFAULT_NER_BACKEND, spacy_model: str = "en_core_web_sm") -> set[str]:
    # Optional stronger NER:
    # spaCy chỉ dùng khi config bật và package/model có sẵn; thiếu thì fallback empty.
    if backend != "spacy":
        return set()
    try:
        import spacy  # type: ignore

        if not hasattr(optional_named_entities, "_nlp"):
            optional_named_entities._nlp = spacy.load(spacy_model)  # type: ignore[attr-defined]
        nlp = optional_named_entities._nlp  # type: ignore[attr-defined]
        doc = nlp(text)
        entities = set()
        for entity in doc.ents:
            if entity.label_ in {"GPE", "LOC", "FAC", "ORG"}:
                entities.update(extract_unigrams_and_bigrams(entity.text))
        return entities
    except Exception:
        return set()


def field_confidence(field_name: str, config: ModelConfig | None = None) -> float:
    weights = config.weak_label_confidence if config is not None else WEAK_LABEL_CONFIDENCE
    return weights.get(field_name, 0.50)


def field_entity_type(field_name: str) -> str:
    return FIELD_ENTITY_TYPES.get(field_name, "context")


def split_keyword_cell(value: object) -> list[str]:
    text = canonical_text(value)
    if not text:
        return []
    return [part.strip() for part in text.split("|") if part.strip()]


def safe_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def choose_coordinate(row: pd.Series) -> tuple[float, float] | None:
    country_lat = safe_float(row.get("country_lat"))
    country_lng = safe_float(row.get("country_lng"))
    if is_valid_coordinate(country_lat, country_lng):
        return country_lat, country_lng
    capital_lat = safe_float(row.get("capital_lat"))
    capital_lng = safe_float(row.get("capital_lng"))
    if is_valid_coordinate(capital_lat, capital_lng):
        return capital_lat, capital_lng
    return None


def is_valid_coordinate(lat: float | None, lng: float | None) -> bool:
    return lat is not None and lng is not None and -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0


def row_terms(row: pd.Series) -> frozenset[str]:
    terms: set[str] = set()
    for field_name in KEYWORD_FIELDS:
        value = row.get(field_name, "")
        parts = split_keyword_cell(value) if "|" in canonical_text(value) else [value]
        for part in parts:
            terms.update(extract_unigrams_and_bigrams(part))
    return frozenset(terms)


def _row_keyword_phrases(row: pd.Series) -> list[tuple[str, str]]:
    phrases: list[tuple[str, str]] = []
    for field_name in KEYWORD_FIELDS:
        if field_name in {"all_kde_keywords", "all_kde_keywords_ascii"}:
            continue
        value = row.get(field_name, "")
        parts = split_keyword_cell(value) if "|" in canonical_text(value) else [value]
        for part in parts:
            text = canonical_text(part)
            if text:
                phrases.append((field_name, text))
    return phrases


def build_context_terms(row: pd.Series) -> set[str]:
    context_values = [
        row.get("country_name", ""),
        row.get("official_name", ""),
        row.get("native_name", ""),
        row.get("capital", ""),
        row.get("region", ""),
        row.get("subregion", ""),
        row.get("iso2", ""),
        row.get("iso3", ""),
    ]
    return extract_unigrams_and_bigrams(" ".join(str(value) for value in context_values))


def load_country_documents(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    include_context_terms: bool = DEFAULT_INCLUDE_CONTEXT_TERMS,
    config: ModelConfig | None = None,
) -> list[GeoDocument]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    documents: list[GeoDocument] = []
    for row_number, row in df.iterrows():
        coordinate = choose_coordinate(row)
        if coordinate is None:
            continue
        iso2 = canonical_text(row.get("iso2")) or f"row-{row_number + 1}"
        cell_id = iso2.upper()
        country_name = str(row.get("country_name") or row.get("country_name_iso") or iso2).strip()
        region = str(row.get("region") or "").strip()
        subregion = str(row.get("subregion") or "").strip()
        context_terms = build_context_terms(row) if include_context_terms else set()
        seen_docs: set[frozenset[str]] = set()
        for phrase_index, (field_name, phrase) in enumerate(_row_keyword_phrases(row), start=1):
            # include_context_terms=False là chế độ chống leakage:
            # keyword phrase không được tự động cộng country/capital/iso vào term set.
            terms = filter_terms(extract_unigrams_and_bigrams(phrase) | context_terms, config.stopwords if config else COMMON_CONTEXT_TERMS)
            if not terms or terms in seen_docs:
                continue
            seen_docs.add(terms)
            documents.append(
                GeoDocument(
                    doc_id=f"{cell_id}:{field_name}:{phrase_index}",
                    cell_id=cell_id,
                    country_name=country_name,
                    iso2=cell_id,
                    region=region,
                    subregion=subregion,
                    source_field=field_name,
                    weak_label_confidence=field_confidence(field_name, config),
                    lat=coordinate[0],
                    lng=coordinate[1],
                    terms=terms,
                    phrase=phrase,
                    entity_type=field_entity_type(field_name),
                )
            )
    if not documents:
        raise ValueError(f"No usable geotagged keyword rows were found in {csv_path}")
    return documents


def _geonames_terms(name: str, ascii_name: str, alternate_names: str, stopwords: Iterable[str]) -> frozenset[str]:
    names = [name, ascii_name]
    names.extend(alternate_names.split(",")[:8] if alternate_names else [])
    terms: set[str] = set()
    for item in names:
        clean = canonical_text(item)
        if clean:
            terms.update(extract_unigrams_and_bigrams(clean))
    return filter_terms(terms, stopwords)


def _geonames_feature_kind(feature_class: str, feature_code: str, population: int, config: ModelConfig) -> str | None:
    if feature_class == "P" and population >= config.min_city_population:
        return "geonames_city"
    if feature_class in {"S", "T", "H"} and feature_code in LANDMARK_FEATURE_CODES:
        return "geonames_landmark"
    return None


def build_geonames_cache(config: ModelConfig, country_cells: dict[str, GridCell]) -> Path:
    """Build cache nhỏ từ allCountries.txt để train không phải stream file lớn nhiều lần."""

    if not config.geonames_path.exists():
        return config.geonames_cache_path
    rows: list[dict[str, object]] = []
    processed_rows = 0
    with config.geonames_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if config.max_geonames_rows > 0 and processed_rows >= config.max_geonames_rows:
                break
            processed_rows += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 19:
                continue
            geoname_id, name, ascii_name, alternate_names = parts[0], parts[1], parts[2], parts[3]
            lat = safe_float(parts[4])
            lng = safe_float(parts[5])
            feature_class = parts[6]
            feature_code = parts[7]
            country_code = canonical_text(parts[8]).upper()
            population = int(safe_float(parts[14]) or 0)
            if country_code not in country_cells or not is_valid_coordinate(lat, lng):
                continue
            source_field = _geonames_feature_kind(feature_class, feature_code, population, config)
            if source_field is None:
                continue
            rows.append(
                {
                    "geoname_id": geoname_id,
                    "name": name,
                    "ascii_name": ascii_name,
                    "alternate_names": alternate_names,
                    "lat": lat,
                    "lng": lng,
                    "country_code": country_code,
                    "source_field": source_field,
                    "population": population,
                    "feature_code": feature_code,
                }
            )
    config.geonames_cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(config.geonames_cache_path, index=False, encoding="utf-8")
    return config.geonames_cache_path


def _geonames_feature_frame(config: ModelConfig, country_cells: dict[str, GridCell]) -> pd.DataFrame:
    if not config.geonames_cache_path.exists():
        build_geonames_cache(config, country_cells)
    if not config.geonames_cache_path.exists():
        return pd.DataFrame()
    return pd.read_csv(config.geonames_cache_path, encoding="utf-8").fillna("")


def load_geonames_documents(config: ModelConfig, country_cells: dict[str, GridCell]) -> list[GeoDocument]:
    """Đọc GeoNames cache thành city/landmark documents có tọa độ thật."""

    city_counts: Counter[str] = Counter()
    landmark_counts: Counter[str] = Counter()
    documents: list[GeoDocument] = []
    frame = _geonames_feature_frame(config, country_cells)
    for _, row in frame.iterrows():
        geoname_id = str(row["geoname_id"])
        name = str(row["name"])
        ascii_name = str(row["ascii_name"])
        alternate_names = str(row["alternate_names"])
        lat = safe_float(row["lat"])
        lng = safe_float(row["lng"])
        country_code = canonical_text(row["country_code"]).upper()
        source_field = str(row["source_field"])
        if country_code not in country_cells or not is_valid_coordinate(lat, lng):
            continue
        if source_field == "geonames_city":
            if city_counts[country_code] >= config.max_cities_per_country:
                continue
            city_counts[country_code] += 1
        elif source_field == "geonames_landmark":
            if landmark_counts[country_code] >= config.max_landmarks_per_country:
                continue
            landmark_counts[country_code] += 1
        else:
            continue
        confidence = config.weak_label_confidence.get(source_field, 0.88)
        terms = _geonames_terms(name, ascii_name, alternate_names, config.stopwords)
        if not terms:
            continue
        cell = country_cells[country_code]
        documents.append(
            GeoDocument(
                doc_id=f"{country_code}:{source_field}:{geoname_id}",
                cell_id=country_code,
                country_name=cell.label,
                iso2=country_code,
                region=cell.region,
                subregion=cell.subregion,
                source_field=source_field,
                weak_label_confidence=confidence,
                lat=float(lat),
                lng=float(lng),
                terms=terms,
                phrase=name,
                entity_type=field_entity_type(source_field),
            )
        )
    return documents


def _osm_terms(row: pd.Series, stopwords: Iterable[str]) -> frozenset[str]:
    names = [
        row.get("name", ""),
        row.get("name_en", ""),
        row.get("alt_name", ""),
        row.get("official_name", ""),
        row.get("short_name", ""),
    ]
    terms: set[str] = set()
    for item in names:
        clean = canonical_text(item)
        if clean:
            terms.update(extract_unigrams_and_bigrams(clean))
    return filter_terms(terms, stopwords)


def _osm_source_entity(source_field: str, osm_type: str = "") -> str:
    if source_field == "osm_city":
        return "city"
    if source_field in {"osm_landmark", "osm_station"}:
        return "landmark"
    if source_field in {"osm_admin_area", "osm_street"}:
        return "admin_area"
    if osm_type in {"street", "road"}:
        return "admin_area"
    return field_entity_type(source_field)


def _osm_feature_frame(config: ModelConfig) -> pd.DataFrame:
    if not config.use_osm_features or not config.osm_cache_path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(config.osm_cache_path, encoding="utf-8").fillna("")
    if config.max_osm_rows > 0:
        frame = frame.head(config.max_osm_rows)
    return frame


def load_osm_documents(config: ModelConfig, country_cells: dict[str, GridCell]) -> list[GeoDocument]:
    """Đọc OSM cache CSV nhỏ; không bao giờ đọc .osm.pbf trực tiếp trong train/app."""

    frame = _osm_feature_frame(config)
    if frame.empty:
        return []
    per_country_counts: Counter[str] = Counter()
    documents: list[GeoDocument] = []
    for row_index, row in frame.iterrows():
        country_code = canonical_text(row.get("country_code") or row.get("iso2")).upper()
        if country_code not in country_cells:
            continue
        if per_country_counts[country_code] >= config.max_osm_features_per_country:
            continue
        lat = safe_float(row.get("lat"))
        lng = safe_float(row.get("lng"))
        if not is_valid_coordinate(lat, lng):
            continue
        source_field = str(row.get("source_field") or "osm_landmark")
        osm_type = canonical_text(row.get("osm_type"))
        entity = str(row.get("entity_type") or _osm_source_entity(source_field, osm_type))
        if entity not in {"city", "landmark", "admin_area"}:
            continue
        terms = _osm_terms(row, config.stopwords)
        phrase = canonical_text(row.get("name") or row.get("name_en") or row.get("official_name"))
        if not terms or not phrase:
            continue
        per_country_counts[country_code] += 1
        confidence = config.weak_label_confidence.get(source_field, 0.90)
        cell = country_cells[country_code]
        osm_id = str(row.get("osm_id") or row_index)
        documents.append(
            GeoDocument(
                doc_id=f"{country_code}:{source_field}:{osm_id}",
                cell_id=country_code,
                country_name=cell.label,
                iso2=country_code,
                region=cell.region,
                subregion=cell.subregion,
                source_field=source_field,
                weak_label_confidence=confidence,
                lat=float(lat),
                lng=float(lng),
                terms=terms,
                phrase=phrase,
                entity_type=entity,
            )
        )
    return documents


def load_training_documents(config: ModelConfig) -> list[GeoDocument]:
    country_documents = load_country_documents(
        config.data_path,
        include_context_terms=config.include_context_terms,
        config=config,
    )
    country_grid = build_grid(country_documents)
    return country_documents + load_geonames_documents(config, country_grid) + load_osm_documents(config, country_grid)


def write_osm_feature_cache(rows: list[dict[str, object]], output_path: str | Path = DEFAULT_OSM_CACHE_PATH) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "osm_id",
        "osm_type",
        "source_field",
        "entity_type",
        "name",
        "name_en",
        "alt_name",
        "official_name",
        "short_name",
        "lat",
        "lng",
        "country_code",
        "tag_key",
        "tag_value",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8")
    return path


def build_grid(documents: Iterable[GeoDocument]) -> dict[str, GridCell]:
    grid: dict[str, GridCell] = {}
    for document in documents:
        if document.cell_id not in grid:
            grid[document.cell_id] = GridCell(
                cell_id=document.cell_id,
                label=document.country_name,
                lat=document.lat,
                lng=document.lng,
                iso2=document.iso2,
                region=document.region,
                subregion=document.subregion,
            )
    if not grid:
        raise ValueError("Cannot build grid C without geotagged documents")
    return grid


def entropy(probabilities: Iterable[float]) -> float:
    # Công thức entropy: H(C) = -sum_c P(c) * log(P(c)).
    # Các xác suất bằng 0 được bỏ qua vì giới hạn p*log(p) tại 0 là 0.
    total = 0.0
    for probability in probabilities:
        if probability > 0.0:
            total -= probability * math.log(probability)
    return total


def build_term_index(documents: list[GeoDocument]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for document in documents:
        for term in document.terms:
            index[term].add(document.doc_id)
    return dict(index)


def create_train_test_split(
    documents: list[GeoDocument],
    test_size: float = DEFAULT_TEST_SIZE,
    random_seed: int = DEFAULT_RANDOM_SEED,
    exclude_identity_from_test: bool = True,
) -> tuple[list[GeoDocument], list[GeoDocument]]:
    """Tách holdout theo từng cell, giữ test không chứa term identity trực tiếp nếu có thể."""

    rng = random.Random(random_seed)
    grouped: dict[str, list[GeoDocument]] = defaultdict(list)
    for document in documents:
        grouped[document.cell_id].append(document)

    train_docs: list[GeoDocument] = []
    test_docs: list[GeoDocument] = []
    for cell_docs in grouped.values():
        shuffled = list(cell_docs)
        rng.shuffle(shuffled)
        test_candidates = [
            document
            for document in shuffled
            if not exclude_identity_from_test or document.source_field not in IDENTITY_SOURCE_FIELDS
        ]
        desired_test_count = max(1, int(round(len(shuffled) * test_size))) if len(shuffled) > 1 else 0
        selected_test_ids = {document.doc_id for document in test_candidates[:desired_test_count]}
        if not selected_test_ids and len(shuffled) > 1:
            selected_test_ids = {shuffled[0].doc_id}
        for document in shuffled:
            if document.doc_id in selected_test_ids and len(shuffled) - len(selected_test_ids) > 0:
                test_docs.append(document)
            else:
                train_docs.append(document)

    if not train_docs or not test_docs:
        raise ValueError("Holdout split needs both train and test documents")
    return train_docs, test_docs


def create_kfold_splits(
    documents: list[GeoDocument],
    folds: int = 5,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> list[tuple[list[GeoDocument], list[GeoDocument]]]:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    rng = random.Random(random_seed)
    grouped: dict[str, list[GeoDocument]] = defaultdict(list)
    for document in documents:
        grouped[document.cell_id].append(document)

    fold_buckets: list[list[GeoDocument]] = [[] for _ in range(folds)]
    for cell_docs in grouped.values():
        candidates = [doc for doc in cell_docs if doc.source_field not in IDENTITY_SOURCE_FIELDS]
        if not candidates:
            candidates = list(cell_docs)
        rng.shuffle(candidates)
        for index, document in enumerate(candidates):
            fold_buckets[index % folds].append(document)

    splits: list[tuple[list[GeoDocument], list[GeoDocument]]] = []
    all_test_ids_by_fold = [{document.doc_id for document in bucket} for bucket in fold_buckets]
    for test_ids in all_test_ids_by_fold:
        test_docs = [document for document in documents if document.doc_id in test_ids]
        train_docs = [document for document in documents if document.doc_id not in test_ids]
        if train_docs and test_docs:
            splits.append((train_docs, test_docs))
    return splits


def cross_validate_config(config: ModelConfig, folds: int = 5, include_bigrams: bool = True) -> dict[str, object]:
    documents = load_training_documents(config)
    splits = create_kfold_splits(documents, folds=folds, random_seed=config.random_seed)
    fold_metrics = []
    for fold_index, (train_docs, test_docs) in enumerate(splits, start=1):
        model = train_lockde_model(config=config, include_bigrams=include_bigrams, documents=train_docs)
        metrics = evaluate_documents(model, test_docs)
        metrics["fold"] = float(fold_index)
        metrics["train_documents"] = float(len(train_docs))
        metrics["test_documents"] = float(len(test_docs))
        fold_metrics.append(metrics)
    if not fold_metrics:
        raise ValueError("No cross-validation folds could be evaluated")
    metric_keys = [key for key in fold_metrics[0] if key not in {"fold", "train_documents", "test_documents"}]
    summary = {f"mean_{key}": float(np.mean([fold[key] for fold in fold_metrics])) for key in metric_keys}
    summary.update({f"std_{key}": float(np.std([fold[key] for fold in fold_metrics])) for key in metric_keys})
    return {"folds": fold_metrics, "summary": summary}


def term_type(term: str) -> str:
    token_count = len(term.split())
    if token_count <= 1:
        return "unigram"
    if token_count == 2:
        return "bigram"
    return f"{token_count}gram"


def build_exact_phrase_index(
    documents: list[GeoDocument],
    stopwords: Iterable[str] = COMMON_CONTEXT_TERMS,
) -> dict[str, ExactPhraseEntry]:
    # Exact phrase index dùng cho scorer riêng ở predict time:
    # chỉ lấy phrase entity mạnh, không đưa food/weather/common context vào.
    phrase_cell_weights: dict[str, Counter[str]] = defaultdict(Counter)
    phrase_entity_counts: dict[str, Counter[str]] = defaultdict(Counter)
    phrase_confidences: dict[str, list[float]] = defaultdict(list)
    phrase_documents: dict[str, list[GeoDocument]] = defaultdict(list)
    for document in documents:
        entity = document.entity_type or field_entity_type(document.source_field)
        if entity not in {"city", "capital", "landmark", "admin_area"}:
            continue
        candidate_terms = filter_terms(extract_unigrams_and_bigrams(document.phrase), stopwords)
        for phrase in candidate_terms:
            if " " not in phrase:
                continue
            phrase_cell_weights[phrase][document.cell_id] += document.weak_label_confidence
            phrase_entity_counts[phrase][entity] += 1
            phrase_confidences[phrase].append(document.weak_label_confidence)
            phrase_documents[phrase].append(document)

    index: dict[str, ExactPhraseEntry] = {}
    for phrase, cell_weights in phrase_cell_weights.items():
        total = float(sum(cell_weights.values()))
        if total <= 0.0:
            continue
        entity = phrase_entity_counts[phrase].most_common(1)[0][0] if phrase_entity_counts[phrase] else "context"
        documents_for_phrase = phrase_documents[phrase]
        coordinate_weight = sum(max(document.weak_label_confidence, 1e-12) for document in documents_for_phrase)
        lat = sum(document.lat * max(document.weak_label_confidence, 1e-12) for document in documents_for_phrase) / coordinate_weight
        lng = sum(document.lng * max(document.weak_label_confidence, 1e-12) for document in documents_for_phrase) / coordinate_weight
        top_cell_id = cell_weights.most_common(1)[0][0]
        best_source = Counter(document.source_field for document in documents_for_phrase).most_common(1)[0][0]
        index[phrase] = ExactPhraseEntry(
            phrase=phrase,
            entity_type=entity,
            n_docs=sum(phrase_entity_counts[phrase].values()),
            weak_label_confidence=float(np.mean(phrase_confidences[phrase])) if phrase_confidences[phrase] else 1.0,
            cell_probs={cell_id: float(weight / total) for cell_id, weight in cell_weights.items()},
            lat=float(lat),
            lng=float(lng),
            country_code=top_cell_id,
            source_field=best_source,
        )
    return index


def compute_igr(
    term_docs: set[str],
    cell_counts: Counter[str],
    total_docs: int,
    term_cell_counts: Counter[str],
) -> tuple[float, float]:
    # Công thức IG/IGR trong file .md:
    # IG(t) = H(C) - H(C|t)
    # IGR(t) = IG(t) / SplitInfo(t), với SplitInfo(t) = -P(t)logP(t)-P(~t)logP(~t).
    p_t = len(term_docs) / total_docs
    p_not_t = 1.0 - p_t
    h_c = entropy(count / total_docs for count in cell_counts.values())

    # Phần H(C|t): entropy phân bố grid cell khi term xuất hiện.
    present_entropy = entropy(count / len(term_docs) for count in term_cell_counts.values()) if term_docs else 0.0

    # Phần H(C|~t): entropy phân bố grid cell khi term không xuất hiện.
    absent_total = total_docs - len(term_docs)
    absent_counts = Counter()
    if absent_total > 0:
        for cell_id, count in cell_counts.items():
            absent_count = count - term_cell_counts.get(cell_id, 0)
            if absent_count > 0:
                absent_counts[cell_id] = absent_count
    absent_entropy = entropy(count / absent_total for count in absent_counts.values()) if absent_total > 0 else 0.0

    conditional_entropy = p_t * present_entropy + p_not_t * absent_entropy
    information_gain = max(0.0, h_c - conditional_entropy)
    split_info = entropy([p_t, p_not_t])
    if split_info <= 0.0:
        return information_gain, 0.0
    return information_gain, min(1.0, max(0.0, information_gain / split_info))


def scott_bandwidth(n_points: int) -> float:
    # Scott's Rule theo đặc tả: h_Scott(t) = |X_t|^(-1/6).
    if n_points <= 0:
        raise ValueError("Scott bandwidth requires at least one point")
    return n_points ** (-1.0 / 6.0)


def locality_adapted_bandwidth(
    n_points: int,
    igr: float,
    lambda_value: float = DEFAULT_LAMBDA,
    base_bandwidth_km: float = DEFAULT_BASE_BANDWIDTH_KM,
    scaling: str = DEFAULT_BANDWIDTH_SCALING,
    alpha: float = DEFAULT_BANDWIDTH_ALPHA,
) -> float:
    # Bandwidth điều chỉnh theo địa phương:
    # h_IGR(t) = base_bandwidth_km * h_Scott(t) * (1 - IGR(t) + lambda).
    # IGR cao nghĩa là term chỉ báo địa lý mạnh, nên bandwidth nhỏ hơn.
    h_scott = scott_bandwidth(n_points)
    if scaling == "exponential":
        # Công thức nâng cấp:
        # h_IGR(t) = base_bandwidth_km * h_Scott(t) * exp(-alpha * IGR(t)) + lambda.
        # alpha lớn làm term địa phương cao tập trung sắc hơn.
        return base_bandwidth_km * h_scott * math.exp(-max(0.0, alpha) * igr) + max(lambda_value, 1e-9)
    return base_bandwidth_km * h_scott * (1.0 - igr + lambda_value)


def gaussian_kernel_1d(normalized_distance: np.ndarray) -> np.ndarray:
    # Kernel Gaussian theo khoảng cách địa lý thật:
    # u = haversine_km(l, l_x) / h_km, K(u)=exp(-0.5*u^2).
    return np.exp(-0.5 * normalized_distance**2)


def haversine_matrix_km(cell_coords: np.ndarray, points: np.ndarray) -> np.ndarray:
    cell_lat = np.radians(cell_coords[:, 0])[:, None]
    cell_lng = np.radians(cell_coords[:, 1])[:, None]
    point_lat = np.radians(points[:, 0])[None, :]
    point_lng = np.radians(points[:, 1])[None, :]
    d_phi = cell_lat - point_lat
    d_lambda = cell_lng - point_lng
    a = np.sin(d_phi / 2.0) ** 2 + np.cos(cell_lat) * np.cos(point_lat) * np.sin(d_lambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(np.clip(a, 0.0, 1.0)), np.sqrt(np.clip(1.0 - a, 0.0, 1.0)))


def kde_density_at_cells(
    points: np.ndarray,
    cells: list[GridCell],
    bandwidth: float,
    sample_weights: np.ndarray | None = None,
    smoothing_epsilon: float = DEFAULT_SMOOTHING_EPSILON,
) -> dict[str, float]:
    # KDE cho từng term theo khoảng cách Haversine km:
    # f_hat_t(l) = 1/(sum_w*h_km) * sum_x w_x*K(d_haversine(l,l_x)/h_km).
    # Ở demo này tích phân p_t(c) trên ô được xấp xỉ bằng mật độ tại tâm cell,
    # rồi chuẩn hóa trên toàn bộ grid C để tạo phân phối xác suất theo cell.
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("KDE points must be a two-column latitude/longitude array")
    if points.shape[0] == 0:
        raise ValueError("KDE requires at least one point")
    if bandwidth <= 0.0:
        raise ValueError("KDE bandwidth must be positive")
    if sample_weights is None:
        weights = np.ones(points.shape[0], dtype=float)
    else:
        weights = np.asarray(sample_weights, dtype=float)
        if weights.shape[0] != points.shape[0]:
            raise ValueError("KDE sample_weights must match the number of points")
        weights = np.maximum(weights, 0.0)
        if float(weights.sum()) <= 0.0:
            weights = np.ones(points.shape[0], dtype=float)
    weights = weights / float(weights.sum())

    cell_coords = np.array([(cell.lat, cell.lng) for cell in cells], dtype=float)
    distances = haversine_matrix_km(cell_coords, points) / bandwidth
    kernels = gaussian_kernel_1d(distances)
    densities = (kernels * weights[None, :]).sum(axis=1) / bandwidth
    if smoothing_epsilon > 0.0:
        # Additive smoothing:
        # p'_t(c) = (p_t(c)+epsilon) / sum_c(p_t(c)+epsilon),
        # giúp product-combination không bị triệt tiêu vì xác suất 0.
        densities = densities + smoothing_epsilon
    density_sum = float(densities.sum())
    if density_sum <= 0.0:
        return {cell.cell_id: 0.0 for cell in cells}
    probabilities = densities / density_sum
    return {cell.cell_id: float(probability) for cell, probability in zip(cells, probabilities)}


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    # Khoảng cách great-circle dùng cho Ripley's K và metric MED/Acc@n.
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def ripley_k(points: np.ndarray, delta_km: float, area_km2: float = EARTH_SURFACE_AREA_KM2) -> float:
    # Ripley's K-function theo SCoP:
    # K_delta(X_t) = area(C) * sum_i |{x_j != x_i : d(x_i,x_j)<delta}| / |X_t|^2.
    # e_i hiệu chỉnh biên trong bài gốc được đặt là 1 vì grid demo dùng toàn cầu.
    n_points = points.shape[0]
    if n_points <= 1:
        return 0.0
    latitudes = np.radians(points[:, 0])
    longitudes = np.radians(points[:, 1])
    d_phi = latitudes[:, None] - latitudes[None, :]
    d_lambda = longitudes[:, None] - longitudes[None, :]
    a = np.sin(d_phi / 2.0) ** 2 + np.cos(latitudes[:, None]) * np.cos(latitudes[None, :]) * np.sin(d_lambda / 2.0) ** 2
    distances = 2.0 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(np.clip(a, 0.0, 1.0)), np.sqrt(np.clip(1.0 - a, 0.0, 1.0)))
    neighbor_mask = distances < delta_km
    np.fill_diagonal(neighbor_mask, False)
    neighbor_sum = int(neighbor_mask.sum())
    return area_km2 * (neighbor_sum / (n_points**2))


def select_scop_bigrams(
    raw_term_points: dict[str, np.ndarray],
    delta_km: float = DEFAULT_SCOP_DELTA_KM,
    top_n: int = DEFAULT_SCOP_TOP_BIGRAMS,
    min_docs: int = DEFAULT_SCOP_MIN_BIGRAM_DOCS,
    selection_mode: str = DEFAULT_SCOP_SELECTION_MODE,
    monte_carlo_samples: int = DEFAULT_SCOP_MONTE_CARLO_SAMPLES,
    confidence: float = DEFAULT_SCOP_CONFIDENCE,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[dict[str, bool], dict[str, float]]:
    # SCoP simplified đúng 3 bước đầu:
    # 1. Candidate terms chỉ là bigram đã extract.
    # 2. Tính Ripley's K cho từng bigram.
    # 3. Chọn top spatial bigrams theo K cao nhất.
    candidate_bigrams = {
        term: points
        for term, points in raw_term_points.items()
        if term_type(term) == "bigram" and points.shape[0] >= min_docs
    }
    k_scores = {term: ripley_k(points, delta_km) for term, points in candidate_bigrams.items()}
    selected_terms: set[str] = set()
    if selection_mode == "monte_carlo":
        # SCoP theo ý tưởng bài gốc:
        # lấy mẫu ngẫu nhiên từ unigram nền, tính confidence band của Ripley's K,
        # rồi chọn bigram nếu K thật vượt biên trên (attraction) hoặc dưới biên dưới (repulsion).
        rng = np.random.default_rng(random_seed)
        lower_q = max(0.0, (1.0 - confidence) / 2.0)
        upper_q = min(1.0, 1.0 - lower_q)
        for bigram, points in candidate_bigrams.items():
            parts = bigram.split()
            parent_terms = [part for part in parts if part in raw_term_points and raw_term_points[part].shape[0] >= points.shape[0]]
            parent_term = max(parent_terms, key=lambda part: raw_term_points[part].shape[0], default=None)
            if parent_term is None:
                continue
            parent_points = raw_term_points[parent_term]
            if parent_points.shape[0] <= points.shape[0]:
                continue
            simulated = []
            for _ in range(max(1, monte_carlo_samples)):
                sample_indexes = rng.choice(parent_points.shape[0], size=points.shape[0], replace=False)
                simulated.append(ripley_k(parent_points[sample_indexes], delta_km))
            lower = float(np.quantile(simulated, lower_q))
            upper = float(np.quantile(simulated, upper_q))
            if k_scores[bigram] > upper or k_scores[bigram] < lower:
                selected_terms.add(bigram)
    else:
        ranked_terms = sorted(
            k_scores,
            key=lambda term: (-k_scores[term], -raw_term_points[term].shape[0], term),
        )
        selected_terms = set(ranked_terms[: max(0, top_n)])
    if top_n > 0 and len(selected_terms) > top_n:
        selected_terms = set(
            sorted(selected_terms, key=lambda term: (-k_scores[term], -raw_term_points[term].shape[0], term))[:top_n]
        )
    selected: dict[str, bool] = {}
    for term, points in raw_term_points.items():
        selected[term] = term_type(term) == "bigram" and points.shape[0] >= min_docs and term in selected_terms
    return selected, k_scores


def train_lockde_model(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    lambda_value: float = DEFAULT_LAMBDA,
    scop_delta_km: float = DEFAULT_SCOP_DELTA_KM,
    scop_top_bigrams: int = DEFAULT_SCOP_TOP_BIGRAMS,
    scop_min_bigram_docs: int = DEFAULT_SCOP_MIN_BIGRAM_DOCS,
    include_bigrams: bool = True,
    min_docs_per_term: int = 1,
    base_bandwidth_km: float = DEFAULT_BASE_BANDWIDTH_KM,
    include_context_terms: bool = DEFAULT_INCLUDE_CONTEXT_TERMS,
    config: ModelConfig | None = None,
    documents: list[GeoDocument] | None = None,
) -> LocKDEModel:
    # Pipeline huấn luyện bám file .md:
    # 1. Load geotagged documents x=<t_x,l_x>.
    # 2. Gán grid C theo quốc gia/lãnh thổ.
    # 3. Trích unigram + candidate bigram.
    # 4. Tính IGR và h_IGR.
    # 5. Fit KDE/ước lượng p_t(c).
    # 6. Lọc bigram bằng SCoP simplified: Ripley's K -> top spatial bigrams.
    if config is not None:
        csv_path = config.data_path
        lambda_value = config.lambda_value
        scop_delta_km = config.scop_delta_km
        scop_top_bigrams = config.scop_top_bigrams
        scop_min_bigram_docs = config.scop_min_bigram_docs
        base_bandwidth_km = config.base_bandwidth_km
        include_context_terms = config.include_context_terms
    else:
        config = ModelConfig(
            data_path=Path(csv_path),
            lambda_value=lambda_value,
            scop_delta_km=scop_delta_km,
            scop_top_bigrams=scop_top_bigrams,
            scop_min_bigram_docs=scop_min_bigram_docs,
            base_bandwidth_km=base_bandwidth_km,
            include_context_terms=include_context_terms,
        )

    if documents is None:
        documents = load_training_documents(config)
    grid = build_grid(documents)
    cells = list(grid.values())
    total_docs = len(documents)
    cell_counts = Counter(document.cell_id for document in documents)
    global_entropy = entropy(count / total_docs for count in cell_counts.values())
    term_index = build_term_index(documents)
    exact_phrase_index = build_exact_phrase_index(documents, config.stopwords)
    entity_index = exact_phrase_index
    document_lookup = {document.doc_id: document for document in documents}

    raw_term_points: dict[str, np.ndarray] = {}
    raw_term_weights: dict[str, np.ndarray] = {}
    term_context_vectors: dict[str, np.ndarray] = {}
    term_entity_types: dict[str, str] = {}
    for term, doc_ids in term_index.items():
        if len(doc_ids) >= min_docs_per_term:
            sorted_doc_ids = sorted(doc_ids)
            raw_term_points[term] = np.array(
                [(document_lookup[doc_id].lat, document_lookup[doc_id].lng) for doc_id in sorted_doc_ids],
                dtype=float,
            )
            raw_term_weights[term] = np.array(
                [document_lookup[doc_id].weak_label_confidence for doc_id in sorted_doc_ids],
                dtype=float,
            )
            entity_counter: Counter[str] = Counter()
            for doc_id in sorted_doc_ids:
                document = document_lookup[doc_id]
                entity_counter[document.entity_type or field_entity_type(document.source_field)] += 1
            dominant_entity = entity_counter.most_common(1)[0][0] if entity_counter else "context"
            term_entity_types[term] = dominant_entity
            term_context_vectors[term] = text_to_context_vector(
                f"{term} {dominant_entity}",
                dimension=config.context_vector_dim,
                backend=config.embedding_backend,
                model_name=config.embedding_model,
            )

    if include_bigrams:
        scop_selected, k_scores = select_scop_bigrams(
            raw_term_points,
            delta_km=scop_delta_km,
            top_n=scop_top_bigrams,
            min_docs=scop_min_bigram_docs,
            selection_mode=config.scop_selection_mode,
            monte_carlo_samples=config.scop_monte_carlo_samples,
            confidence=config.scop_confidence,
            random_seed=config.random_seed,
        )
    else:
        scop_selected, k_scores = {}, {}

    term_models: dict[str, TermModel] = {}
    for term, doc_ids in term_index.items():
        if len(doc_ids) < min_docs_per_term:
            continue
        this_type = term_type(term)
        if this_type != "unigram" and (
            not include_bigrams or this_type != "bigram" or not scop_selected.get(term, False)
        ):
            continue

        term_cell_counts = Counter(document_lookup[doc_id].cell_id for doc_id in doc_ids)
        information_gain, igr = compute_igr(doc_ids, cell_counts, total_docs, term_cell_counts)
        h_scott = scott_bandwidth(len(doc_ids))
        h_igr = locality_adapted_bandwidth(
            len(doc_ids),
            igr,
            lambda_value,
            base_bandwidth_km,
            scaling=config.bandwidth_scaling,
            alpha=config.bandwidth_alpha,
        )
        points = raw_term_points[term]
        sample_weights = raw_term_weights[term]
        weak_confidence = float(np.average(sample_weights)) if len(sample_weights) else 1.0
        cell_probs = kde_density_at_cells(
            points,
            cells,
            h_igr,
            sample_weights=sample_weights,
            smoothing_epsilon=config.smoothing_epsilon,
        )
        term_models[term] = TermModel(
            term=term,
            term_type=this_type,
            n_docs=len(doc_ids),
            p_t=len(doc_ids) / total_docs,
            information_gain=information_gain,
            information_gain_ratio=igr,
            scott_bandwidth=h_scott,
            bandwidth=h_igr,
            points=points,
            sample_weights=sample_weights,
            cell_probs=cell_probs,
            weak_label_confidence=weak_confidence,
            entity_type=term_entity_types.get(term, "context"),
            context_vector=term_context_vectors.get(term),
            ripley_k=k_scores.get(term),
            selected_by_scop=this_type == "bigram" and scop_selected.get(term, False),
        )

    if not term_models:
        raise ValueError("Training produced no usable terms")

    return LocKDEModel(
        grid=grid,
        term_models=term_models,
        exact_phrase_index=exact_phrase_index,
        entity_index=entity_index,
        global_entropy=global_entropy,
        lambda_value=lambda_value,
        scop_delta_km=scop_delta_km,
        scop_top_bigrams=scop_top_bigrams,
        scop_min_bigram_docs=scop_min_bigram_docs,
        base_bandwidth_km=base_bandwidth_km,
        include_bigrams=include_bigrams,
        metadata={
            "schema_version": MODEL_SCHEMA_VERSION,
            "config_hash": config_hash(config),
            "data_hash": file_hash(config.data_path),
            "geonames_cache_hash": file_hash(config.geonames_cache_path),
            "osm_cache_hash": file_hash(config.osm_cache_path),
            "csv_path": str(csv_path),
            "mode": "unigram+scop_bigrams" if include_bigrams else "unigram_only",
            "documents": total_docs,
            "cells": len(grid),
            "terms": len(term_models),
            "exact_phrases": len(exact_phrase_index),
            "osm_documents": sum(1 for document in documents if document.source_field.startswith("osm_")),
            "geonames_documents": sum(1 for document in documents if document.source_field.startswith("geonames_")),
            "unigrams": sum(1 for model in term_models.values() if model.term_type == "unigram"),
            "candidate_bigrams": len(k_scores),
            "selected_bigrams": sum(1 for model in term_models.values() if model.selected_by_scop),
            "weak_labeling": "field_confidence_weighted",
            "contextual_embedding": config.embedding_backend,
            "ner_backend": config.ner_backend,
            "include_context_terms": include_context_terms,
            "base_bandwidth_km": base_bandwidth_km,
            "bandwidth_scaling": config.bandwidth_scaling,
            "bandwidth_alpha": config.bandwidth_alpha,
            "smoothing_epsilon": config.smoothing_epsilon,
            "prediction_combination": config.prediction_combination,
            "scop_selection_mode": config.scop_selection_mode,
            "scop_monte_carlo_samples": config.scop_monte_carlo_samples,
            "scop_confidence": config.scop_confidence,
            "hierarchical_prediction": True,
            "kde_extrapolation": True,
        },
        context_vector_dim=config.context_vector_dim,
        contextual_weight=config.contextual_weight,
        ner_weight=config.ner_weight,
        common_term_penalty=config.common_term_penalty,
        exact_phrase_boost=config.exact_phrase_boost,
        smoothing_epsilon=config.smoothing_epsilon,
        bandwidth_scaling=config.bandwidth_scaling,
        bandwidth_alpha=config.bandwidth_alpha,
        prediction_combination=config.prediction_combination,
        scop_selection_mode=config.scop_selection_mode,
        scop_monte_carlo_samples=config.scop_monte_carlo_samples,
        scop_confidence=config.scop_confidence,
        embedding_backend=config.embedding_backend,
        embedding_model=config.embedding_model,
        ner_backend=config.ner_backend,
        spacy_model=config.spacy_model,
        entity_prior_weights=config.entity_prior_weights,
        query_type_weights=config.query_type_weights,
        stopwords=config.stopwords,
    )


def compare_unigram_only_with_scop(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    lambda_value: float = DEFAULT_LAMBDA,
    scop_delta_km: float = DEFAULT_SCOP_DELTA_KM,
    scop_top_bigrams: int = DEFAULT_SCOP_TOP_BIGRAMS,
    scop_min_bigram_docs: int = DEFAULT_SCOP_MIN_BIGRAM_DOCS,
    acc_km: float = 500.0,
    config: ModelConfig | None = None,
) -> dict[str, dict[str, float] | dict[str, object]]:
    # So sánh bước 4 trong SCoP simplified:
    # model A = unigram-only LocKDE; model B = LocKDE + top spatial bigrams.
    if config is None:
        config = ModelConfig(
            data_path=Path(csv_path),
            lambda_value=lambda_value,
            scop_delta_km=scop_delta_km,
            scop_top_bigrams=scop_top_bigrams,
            scop_min_bigram_docs=scop_min_bigram_docs,
        )
    documents = load_training_documents(config)
    train_docs, test_docs = create_train_test_split(documents, config.test_size, config.random_seed)
    unigram_model = train_lockde_model(
        config=config,
        include_bigrams=False,
        documents=train_docs,
    )
    scop_model = train_lockde_model(
        config=config,
        include_bigrams=True,
        documents=train_docs,
    )
    unigram_metrics = evaluate_documents(unigram_model, test_docs, acc_km=acc_km)
    scop_metrics = evaluate_documents(scop_model, test_docs, acc_km=acc_km)
    acc_key = f"accuracy_at_{int(acc_km)}km"
    return {
        "unigram_only": unigram_metrics,
        "scop_bigrams": scop_metrics,
        "delta": {
            "median_error_distance_km": scop_metrics["median_error_distance_km"]
            - unigram_metrics["median_error_distance_km"],
            "median_extrapolated_error_distance_km": scop_metrics["median_extrapolated_error_distance_km"]
            - unigram_metrics["median_extrapolated_error_distance_km"],
            "median_entity_error_distance_km": scop_metrics["median_entity_error_distance_km"]
            - unigram_metrics["median_entity_error_distance_km"],
            "accuracy": scop_metrics["accuracy"] - unigram_metrics["accuracy"],
            acc_key: scop_metrics[acc_key] - unigram_metrics[acc_key],
            f"extrapolated_{acc_key}": scop_metrics[f"extrapolated_{acc_key}"]
            - unigram_metrics[f"extrapolated_{acc_key}"],
            f"entity_{acc_key}": scop_metrics[f"entity_{acc_key}"] - unigram_metrics[f"entity_{acc_key}"],
        },
        "metadata": {
            "unigram_terms": unigram_model.metadata["terms"],
            "candidate_bigrams": scop_model.metadata["candidate_bigrams"],
            "selected_bigrams": scop_model.metadata["selected_bigrams"],
            "scop_top_bigrams": config.scop_top_bigrams,
            "scop_delta_km": config.scop_delta_km,
            "train_documents": len(train_docs),
            "test_documents": len(test_docs),
            "include_context_terms": config.include_context_terms,
        },
    }


def train_with_holdout(
    config: ModelConfig,
    include_bigrams: bool = True,
) -> tuple[LocKDEModel, list[GeoDocument], list[GeoDocument]]:
    documents = load_training_documents(config)
    train_docs, test_docs = create_train_test_split(documents, config.test_size, config.random_seed)
    model = train_lockde_model(config=config, include_bigrams=include_bigrams, documents=train_docs)
    return model, train_docs, test_docs


def document_query_type(document: GeoDocument) -> str | None:
    if document.entity_type in {"city", "capital"} or document.source_field in {"geonames_city", "osm_city", "city_keywords", "capital"}:
        return "city"
    if document.entity_type == "landmark" or document.source_field in {"geonames_landmark", "osm_landmark", "osm_station", "landmark_keywords"}:
        return "landmark"
    if document.source_field == "food_specialty_keywords":
        return "food"
    if document.source_field in {"weather_profile", "weather_keywords"}:
        return "weather"
    if document.entity_type == "admin_area" or document.source_field in {"admin_area_keywords", "osm_admin_area", "osm_street"}:
        return "admin_area"
    return None


def synthetic_tweet_text(document: GeoDocument, query_type: str) -> str:
    phrase = document.phrase or " ".join(sorted(document.terms)[:4])
    templates = {
        "city": "walking around {phrase} this afternoon",
        "landmark": "photos near {phrase} on my trip",
        "food": "trying {phrase} for dinner tonight",
        "weather": "{phrase} weather today feels intense",
        "admin_area": "traffic around {phrase} this morning",
    }
    return templates.get(query_type, "visiting {phrase} today").format(phrase=phrase)


def generate_synthetic_tweets(
    documents: list[GeoDocument],
    max_per_type: int = 500,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> list[SyntheticTweet]:
    """Tạo test tweets mô phỏng theo query type để đánh giá lỗi theo nhóm."""

    rng = random.Random(random_seed)
    grouped: dict[str, list[GeoDocument]] = defaultdict(list)
    for document in documents:
        query_type = document_query_type(document)
        if query_type and document.phrase:
            grouped[query_type].append(document)

    tweets: list[SyntheticTweet] = []
    for query_type, items in sorted(grouped.items()):
        rng.shuffle(items)
        for document in items[:max_per_type]:
            tweets.append(
                SyntheticTweet(
                    query_type=query_type,
                    text=synthetic_tweet_text(document, query_type),
                    cell_id=document.cell_id,
                    label=document.country_name,
                    lat=document.lat,
                    lng=document.lng,
                )
            )
    return tweets


def write_synthetic_tweets_csv(tweets: list[SyntheticTweet], path: str | Path = DEFAULT_TWEETS_TEST_PATH) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "query_type": tweet.query_type,
            "text": tweet.text,
            "cell_id": tweet.cell_id,
            "label": tweet.label,
            "lat": tweet.lat,
            "lng": tweet.lng,
        }
        for tweet in tweets
    ]
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8")


def load_synthetic_tweets_csv(path: str | Path = DEFAULT_TWEETS_TEST_PATH) -> list[SyntheticTweet]:
    input_path = Path(path)
    if not input_path.exists():
        return []
    df = pd.read_csv(input_path, encoding="utf-8").fillna("")
    return [
        SyntheticTweet(
            query_type=str(row["query_type"]),
            text=str(row["text"]),
            cell_id=str(row["cell_id"]),
            label=str(row["label"]),
            lat=float(row["lat"]),
            lng=float(row["lng"]),
        )
        for _, row in df.iterrows()
    ]


def prediction_terms(text: str, model: LocKDEModel) -> list[str]:
    candidates = filter_terms(extract_unigrams_and_bigrams(text), model.stopwords)
    matched = [term for term in candidates if term in model.term_models]
    return sorted(matched, key=lambda term: (-model.term_models[term].information_gain_ratio, term))


def detect_query_type(text: str, model: LocKDEModel, exact_terms: Iterable[str] | None = None) -> str:
    exact_terms = list(exact_terms or [])
    exact_entities = [model.exact_phrase_index[term].entity_type for term in exact_terms if term in model.exact_phrase_index]
    if any(entity in {"landmark"} for entity in exact_entities):
        return "landmark"
    if any(entity in {"city", "capital"} for entity in exact_entities):
        return "city"
    if any(entity == "admin_area" for entity in exact_entities):
        return "admin_area"
    tokens = filter_terms(extract_unigrams_and_bigrams(text), model.stopwords)
    if tokens & WEATHER_HINT_TERMS:
        return "weather"
    if tokens & FOOD_HINT_TERMS:
        return "food"
    if tokens & STATION_HINT_TERMS:
        return "landmark"
    matched_entities = [model.term_models[term].entity_type for term in tokens if term in model.term_models]
    if any(entity in {"landmark"} for entity in matched_entities):
        return "landmark"
    if any(entity in {"city", "capital"} for entity in matched_entities):
        return "city"
    if any(entity == "admin_area" for entity in matched_entities):
        return "admin_area"
    if any(entity in {"country", "country_code"} for entity in matched_entities):
        return "country"
    return "general"


def query_type_weight(model: LocKDEModel, query_type: str, key: str, default: float = 1.0) -> float:
    weights = model.query_type_weights.get(query_type) or model.query_type_weights.get("general", {})
    return float(weights.get(key, default))


def exact_phrase_entity_terms(text: str, model: LocKDEModel) -> list[str]:
    # Exact-match scorer:
    # cụm city/landmark/admin xuất hiện nguyên phrase được tách riêng trước KDE soft score.
    # Ví dụ "Eiffel Tower" phải mạnh hơn unigram chung như "tower".
    candidates = filter_terms(extract_unigrams_and_bigrams(text), model.stopwords)
    exact_terms = []
    for term in candidates:
        entry = model.exact_phrase_index.get(term)
        if entry is not None and entry.entity_type in {"city", "capital", "landmark", "admin_area"}:
            exact_terms.append(term)
    return sorted(
        exact_terms,
        key=lambda term: (
            -model.exact_phrase_index[term].weak_label_confidence,
            -len(term.split()),
            term,
        ),
    )


def exact_phrase_cell_scores(
    exact_terms: Iterable[str],
    term_weight_details: dict[str, tuple[float, float, float]],
    model: LocKDEModel,
    query_type: str = "general",
) -> tuple[dict[str, float], dict[str, float]]:
    # Cộng một prior trực tiếp vào cell thắng của phrase exact.
    # KDE vẫn còn nguyên vai trò fallback/soft score cho các term không exact.
    phrase_scores: dict[str, float] = defaultdict(float)
    term_scores: dict[str, float] = {}
    for term in exact_terms:
        entry = model.exact_phrase_index.get(term)
        if entry is None or not entry.cell_probs:
            continue
        top_cell_id, phrase_probability = max(entry.cell_probs.items(), key=lambda item: item[1])
        entity_prior = model.entity_prior_weights.get(entry.entity_type, model.entity_prior_weights.get("context", 1.0))
        default_weight = entry.weak_label_confidence * entity_prior * (1.0 + model.ner_weight)
        weight = term_weight_details.get(term, (default_weight, 0.0, entity_prior))[0]
        exact_multiplier = query_type_weight(model, query_type, "exact", 1.0)
        entity_multiplier = query_type_weight(model, query_type, entry.entity_type, 1.0)
        exact_score = weight * phrase_probability * model.exact_phrase_boost * exact_multiplier * entity_multiplier
        phrase_scores[top_cell_id] += exact_score
        term_scores[term] = exact_score
    return dict(phrase_scores), term_scores


def entity_bonus(term_model: TermModel, term: str, model: LocKDEModel, query_entities: set[str]) -> float:
    # NER/gazetteer nhẹ: term thuộc country/city/admin/landmark được tăng trọng số,
    # còn từ chung như "and", "near", "old" bị giảm để bớt nhiễu ngữ cảnh.
    if term in model.stopwords:
        return max(0.0, 1.0 - model.common_term_penalty)
    prior = model.entity_prior_weights.get(term_model.entity_type, model.entity_prior_weights.get("context", 1.0))
    if term in query_entities or term_model.entity_type in NAMED_ENTITY_TYPES:
        return prior * (1.0 + model.ner_weight)
    return prior


def hybrid_term_weight(
    term: str,
    term_model: TermModel,
    query_vector: np.ndarray,
    model: LocKDEModel,
    query_entities: set[str],
    query_type: str = "general",
) -> tuple[float, float, float]:
    # Hybrid weighting:
    # weight = IGR * weak_label_confidence * NER_bonus * (1 + alpha * contextual_similarity).
    context_similarity = cosine_similarity(query_vector, term_model.context_vector)
    ner_bonus = entity_bonus(term_model, term, model, query_entities)
    context_bonus = 1.0 + model.contextual_weight * context_similarity
    exact_bonus = model.exact_phrase_boost if " " in term and term_model.entity_type in {"city", "capital", "landmark", "admin_area"} else 1.0
    # TF-IDF kết hợp IGR:
    # w_t = IGR(t) * log(N / df_t) * weak_conf * entity/context/exact bonuses.
    # IDF giúp giảm ảnh hưởng của term quá phổ biến toàn cục.
    total_docs = max(1.0, float(model.metadata.get("documents", term_model.n_docs)))
    idf = math.log((total_docs + 1.0) / (term_model.n_docs + 1.0)) + 1.0
    kde_multiplier = query_type_weight(model, query_type, "kde", 1.0)
    entity_multiplier = query_type_weight(model, query_type, term_model.entity_type, 1.0)
    weight = (
        term_model.information_gain_ratio
        * idf
        * term_model.weak_label_confidence
        * ner_bonus
        * context_bonus
        * exact_bonus
        * kde_multiplier
        * entity_multiplier
    )
    return weight, context_similarity, ner_bonus


def combine_term_cell_scores(
    kde_terms: Iterable[str],
    term_weight_details: dict[str, tuple[float, float, float]],
    model: LocKDEModel,
) -> dict[str, float]:
    # Hai công thức kết hợp:
    # sum:     p(c|x) = sum_t w_t * p_t(c)
    # product: p(c|x) = product_t p'_t(c)^w_t, tính trong log-space để tránh underflow.
    cell_scores = {cell_id: 0.0 for cell_id in model.grid}
    terms = list(kde_terms)
    if model.prediction_combination == "product" and terms:
        log_scores = {cell_id: 0.0 for cell_id in model.grid}
        total_weight = 0.0
        epsilon = max(model.smoothing_epsilon, 1e-12)
        for term in terms:
            term_model = model.term_models[term]
            weight = max(0.0, term_weight_details[term][0])
            total_weight += weight
            for cell_id in model.grid:
                probability = max(term_model.cell_probs.get(cell_id, 0.0), epsilon)
                log_scores[cell_id] += weight * math.log(probability)
        if total_weight > 0.0:
            max_log = max(log_scores.values())
            return {cell_id: math.exp(score - max_log) for cell_id, score in log_scores.items()}
    for term in terms:
        term_model = model.term_models[term]
        weight = term_weight_details[term][0]
        for cell_id, probability in term_model.cell_probs.items():
            cell_scores[cell_id] += weight * probability
    return cell_scores


def aggregate_hierarchy_scores(cell_scores: dict[str, float], model: LocKDEModel) -> tuple[dict[str, float], dict[str, float]]:
    region_scores: dict[str, float] = defaultdict(float)
    subregion_scores: dict[str, float] = defaultdict(float)
    for cell_id, score in cell_scores.items():
        cell = model.grid[cell_id]
        if cell.region:
            region_scores[cell.region] += score
        if cell.subregion:
            subregion_scores[cell.subregion] += score
    return dict(region_scores), dict(subregion_scores)


def weighted_extrapolated_coordinate(
    cell_scores: dict[str, float],
    model: LocKDEModel,
    limit: int = 10,
    min_relative_score: float = 0.25,
) -> tuple[float, float]:
    # KDE extrapolation:
    # thay vì chỉ trả tâm cell train, lấy trung bình trọng số các cell có xác suất cao nhất.
    # Điều này cho phép tọa độ rơi giữa các cell mạnh, tức là dự đoán mềm ngoài tâm grid train.
    ranked_all = sorted(cell_scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked_all:
        raise ValueError("Cannot extrapolate coordinate without cell scores")
    top_score = ranked_all[0][1]
    ranked = [(cell_id, score) for cell_id, score in ranked_all[:limit] if score >= top_score * min_relative_score]
    if not ranked:
        ranked = ranked_all[:1]
    total = sum(score for _, score in ranked)
    if total <= 0.0:
        best_cell = model.grid[ranked[0][0]]
        return best_cell.lat, best_cell.lng
    lat = sum(model.grid[cell_id].lat * score for cell_id, score in ranked) / total
    lng = sum(model.grid[cell_id].lng * score for cell_id, score in ranked) / total
    return float(lat), float(lng)


def select_predicted_entity(
    exact_terms: Iterable[str],
    exact_term_scores: dict[str, float],
    predicted_cell_id: str,
    model: LocKDEModel,
) -> tuple[str, str, float | None, float | None, float]:
    best: tuple[str, str, float | None, float | None, float] = ("", "", None, None, 0.0)
    for term in exact_terms:
        entry = model.exact_phrase_index.get(term)
        if entry is None:
            continue
        cell_probability = entry.cell_probs.get(predicted_cell_id, 0.0)
        score = exact_term_scores.get(term, 0.0) + cell_probability * entry.weak_label_confidence
        if score > best[4]:
            best = (entry.phrase, entry.entity_type, entry.lat, entry.lng, float(score))
    return best


def predict_location(text: str, model: LocKDEModel) -> PredictionResult:
    # Công thức dự đoán:
    # p(c|x) = sum_{t in t_x} w_t * p_t(c).
    # w_t là hybrid weight: IGR + weak-label confidence + NER bonus + contextual similarity.
    kde_matched_terms = prediction_terms(text, model)
    exact_terms = exact_phrase_entity_terms(text, model)
    query_type = detect_query_type(text, model, exact_terms)
    matched_terms = list(kde_matched_terms)
    for term in exact_terms:
        if term not in model.term_models and term not in matched_terms:
            matched_terms.append(term)
    if not kde_matched_terms and not exact_terms:
        raise ValueError("No trained KDE terms matched the input text")

    query_vector = text_to_context_vector(
        text,
        model.context_vector_dim,
        backend=model.embedding_backend,
        model_name=model.embedding_model,
    )
    query_entities = optional_named_entities(text, backend=model.ner_backend, spacy_model=model.spacy_model)
    term_weight_details: dict[str, tuple[float, float, float]] = {}
    for term in kde_matched_terms:
        term_model = model.term_models[term]
        weight, context_similarity, ner_bonus = hybrid_term_weight(
            term,
            term_model,
            query_vector,
            model,
            query_entities,
            query_type=query_type,
        )
        term_weight_details[term] = (weight, context_similarity, ner_bonus)

    cell_scores = combine_term_cell_scores(kde_matched_terms, term_weight_details, model)
    exact_cell_scores, exact_term_scores = exact_phrase_cell_scores(exact_terms, term_weight_details, model, query_type=query_type)
    for cell_id, score in exact_cell_scores.items():
        cell_scores[cell_id] += score

    total_score = sum(cell_scores.values())
    if total_score <= 0.0:
        equal_weight = 1.0 / len(cell_scores)
        cell_scores = {cell_id: equal_weight for cell_id in cell_scores}
    else:
        cell_scores = {cell_id: score / total_score for cell_id, score in cell_scores.items()}

    predicted_cell_id, score = max(cell_scores.items(), key=lambda item: item[1])
    predicted_cell = model.grid[predicted_cell_id]
    region_scores, subregion_scores = aggregate_hierarchy_scores(cell_scores, model)
    predicted_region = max(region_scores.items(), key=lambda item: item[1])[0] if region_scores else predicted_cell.region
    predicted_subregion = (
        max(subregion_scores.items(), key=lambda item: item[1])[0] if subregion_scores else predicted_cell.subregion
    )
    extrapolated_lat, extrapolated_lng = weighted_extrapolated_coordinate(cell_scores, model)
    predicted_entity, predicted_entity_type, predicted_entity_lat, predicted_entity_lng, predicted_entity_score = select_predicted_entity(
        exact_terms,
        exact_term_scores,
        predicted_cell_id,
        model,
    )
    contributions = []
    for term in kde_matched_terms:
        term_model = model.term_models[term]
        contributions.append(
            PredictionContribution(
                term=term,
                term_type=term_model.term_type,
                weight=term_weight_details[term][0],
                igr=term_model.information_gain_ratio,
                bandwidth=term_model.bandwidth,
                probability_at_prediction=term_model.cell_probs[predicted_cell_id],
                weak_label_confidence=term_model.weak_label_confidence,
                entity_type=term_model.entity_type,
                context_similarity=term_weight_details[term][1],
                ner_bonus=term_weight_details[term][2],
                hybrid_weight=term_weight_details[term][0],
                exact_phrase_score=exact_term_scores.get(term, 0.0),
            )
        )
    for term in exact_terms:
        if term in model.term_models:
            continue
        entry = model.exact_phrase_index[term]
        exact_score = exact_term_scores.get(term, 0.0)
        contributions.append(
            PredictionContribution(
                term=term,
                term_type="exact_phrase",
                weight=exact_score,
                igr=0.0,
                bandwidth=0.0,
                probability_at_prediction=entry.cell_probs.get(predicted_cell_id, 0.0),
                weak_label_confidence=entry.weak_label_confidence,
                entity_type=entry.entity_type,
                context_similarity=0.0,
                ner_bonus=model.entity_prior_weights.get(entry.entity_type, 1.0),
                hybrid_weight=exact_score,
                exact_phrase_score=exact_score,
            )
        )
    contributions.sort(
        key=lambda item: item.weight * item.probability_at_prediction + item.exact_phrase_score,
        reverse=True,
    )
    return PredictionResult(
        text=text,
        matched_terms=matched_terms,
        predicted_cell=predicted_cell,
        predicted_lat=predicted_cell.lat,
        predicted_lng=predicted_cell.lng,
        extrapolated_lat=extrapolated_lat,
        extrapolated_lng=extrapolated_lng,
        predicted_region=predicted_region,
        predicted_subregion=predicted_subregion,
        score=score,
        cell_scores=cell_scores,
        region_scores=region_scores,
        subregion_scores=subregion_scores,
        contributions=contributions,
        exact_phrase_terms=exact_terms,
        query_type=query_type,
        predicted_entity=predicted_entity,
        predicted_entity_type=predicted_entity_type,
        predicted_entity_lat=predicted_entity_lat,
        predicted_entity_lng=predicted_entity_lng,
        predicted_entity_score=predicted_entity_score,
    )


def top_cells(result: PredictionResult, model: LocKDEModel, limit: int = 25) -> list[tuple[GridCell, float]]:
    ranked = sorted(result.cell_scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [(model.grid[cell_id], score) for cell_id, score in ranked]


def predict_batch_frame(
    frame: pd.DataFrame,
    model: LocKDEModel,
    text_column: str = "text",
    actual_lat_column: str | None = None,
    actual_lng_column: str | None = None,
    cell_column: str | None = None,
    max_rows: int = 250,
) -> pd.DataFrame:
    # Batch prediction workflow cho Streamlit CSV upload:
    # 1. đọc text từng dòng,
    # 2. chạy cùng công thức p(c|x) như predict_location,
    # 3. nếu có lat/lng thật thì tính MED-style distance cho từng dòng,
    # 4. nếu có cell thật thì tính đúng/sai theo cell.
    rows: list[dict[str, object]] = []
    if text_column not in frame.columns:
        raise ValueError(f"Text column '{text_column}' was not found in uploaded data")
    limited = frame.head(max(0, max_rows))
    for row_index, row in limited.iterrows():
        text = str(row.get(text_column, "")).strip()
        output: dict[str, object] = {
            "row": int(row_index),
            "text": text,
            "status": "ok",
        }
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
                "query_type": result.query_type,
                "predicted_entity": result.predicted_entity,
                "predicted_entity_type": result.predicted_entity_type,
                "predicted_entity_lat": result.predicted_entity_lat,
                "predicted_entity_lng": result.predicted_entity_lng,
                "matched_terms": ", ".join(result.matched_terms),
                "exact_phrase_terms": ", ".join(result.exact_phrase_terms),
            }
        )

        actual_lat = safe_float(row.get(actual_lat_column)) if actual_lat_column else None
        actual_lng = safe_float(row.get(actual_lng_column)) if actual_lng_column else None
        if is_valid_coordinate(actual_lat, actual_lng):
            output["actual_lat"] = actual_lat
            output["actual_lng"] = actual_lng
            output["centroid_error_km"] = haversine_km(actual_lat, actual_lng, result.predicted_lat, result.predicted_lng)
            output["extrapolated_error_km"] = haversine_km(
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


def evaluate_documents(model: LocKDEModel, documents: list[GeoDocument], acc_km: float = 500.0) -> dict[str, float]:
    # Metric đánh giá theo file .md:
    # MED = median error distance, Accuracy = đúng cell,
    # Acc@n = tỷ lệ dự đoán cách tọa độ thật không quá n km.
    centroid_distances: list[float] = []
    extrapolated_distances: list[float] = []
    entity_distances: list[float] = []
    correct_cells = 0
    within_km = 0
    extrapolated_within_km = 0
    entity_within_km = 0
    weighted_within_sum = 0.0
    weight_sum = 0.0
    evaluated = 0
    for document in documents:
        if not document.terms:
            continue
        text = " ".join(sorted(document.terms))
        try:
            result = predict_location(text, model)
        except ValueError:
            continue
        evaluated += 1
        distance = haversine_km(document.lat, document.lng, result.predicted_lat, result.predicted_lng)
        extrapolated_distance = haversine_km(document.lat, document.lng, result.extrapolated_lat, result.extrapolated_lng)
        centroid_distances.append(distance)
        extrapolated_distances.append(extrapolated_distance)
        if is_valid_coordinate(result.predicted_entity_lat, result.predicted_entity_lng):
            entity_distance = haversine_km(document.lat, document.lng, result.predicted_entity_lat, result.predicted_entity_lng)
        else:
            entity_distance = extrapolated_distance
        entity_distances.append(entity_distance)
        if result.predicted_cell.cell_id == document.cell_id:
            correct_cells += 1
        if distance <= acc_km:
            within_km += 1
        document_weight = float(np.mean([item.hybrid_weight for item in result.contributions])) if result.contributions else 1.0
        document_weight = max(document_weight, 1e-12)
        weight_sum += document_weight
        if distance <= acc_km:
            weighted_within_sum += document_weight
        if extrapolated_distance <= acc_km:
            extrapolated_within_km += 1
        if entity_distance <= acc_km:
            entity_within_km += 1
    if evaluated == 0:
        raise ValueError("No documents could be evaluated")
    return {
        "evaluated": float(evaluated),
        "median_error_distance_km": float(np.median(centroid_distances)),
        "median_extrapolated_error_distance_km": float(np.median(extrapolated_distances)),
        "median_entity_error_distance_km": float(np.median(entity_distances)),
        "accuracy": correct_cells / evaluated,
        f"accuracy_at_{int(acc_km)}km": within_km / evaluated,
        f"weighted_accuracy_at_{int(acc_km)}km": weighted_within_sum / weight_sum if weight_sum > 0.0 else 0.0,
        f"extrapolated_accuracy_at_{int(acc_km)}km": extrapolated_within_km / evaluated,
        f"entity_accuracy_at_{int(acc_km)}km": entity_within_km / evaluated,
    }


def evaluate_synthetic_tweets(model: LocKDEModel, tweets: list[SyntheticTweet], acc_km: float = 500.0) -> dict[str, object]:
    by_type: dict[str, list[GeoDocument]] = defaultdict(list)
    for index, tweet in enumerate(tweets):
        by_type[tweet.query_type].append(
            GeoDocument(
                doc_id=f"synthetic:{tweet.query_type}:{index}",
                cell_id=tweet.cell_id,
                country_name=tweet.label,
                iso2=tweet.cell_id,
                region="",
                subregion="",
                source_field=f"synthetic_{tweet.query_type}",
                weak_label_confidence=1.0,
                lat=tweet.lat,
                lng=tweet.lng,
                terms=filter_terms(extract_unigrams_and_bigrams(tweet.text), model.stopwords),
                phrase=tweet.text,
            )
        )
    results: dict[str, object] = {}
    all_docs: list[GeoDocument] = []
    for query_type, docs in sorted(by_type.items()):
        all_docs.extend(docs)
        try:
            results[query_type] = evaluate_documents(model, docs, acc_km=acc_km)
        except ValueError:
            results[query_type] = {"evaluated": 0.0}
    if all_docs:
        try:
            results["overall"] = evaluate_documents(model, all_docs, acc_km=acc_km)
        except ValueError:
            results["overall"] = {"evaluated": 0.0}
    return results


def synthetic_confusion_report(
    model: LocKDEModel,
    tweets: list[SyntheticTweet],
    limit_per_type: int = 20,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for tweet in tweets:
        try:
            result = predict_location(tweet.text, model)
        except ValueError:
            rows.append(
                {
                    "query_type": tweet.query_type,
                    "text": tweet.text,
                    "true_cell": tweet.cell_id,
                    "true_label": tweet.label,
                    "predicted_cell": "",
                    "predicted_label": "",
                    "predicted_entity": "",
                    "predicted_entity_type": "",
                    "query_type_detected": "",
                    "error_km": math.inf,
                    "matched_terms": "",
                }
            )
            continue
        error_km = haversine_km(tweet.lat, tweet.lng, result.predicted_lat, result.predicted_lng)
        if result.predicted_cell.cell_id == tweet.cell_id:
            continue
        rows.append(
            {
                "query_type": tweet.query_type,
                "text": tweet.text,
                "true_cell": tweet.cell_id,
                "true_label": tweet.label,
                "predicted_cell": result.predicted_cell.cell_id,
                "predicted_label": result.predicted_cell.label,
                "predicted_entity": result.predicted_entity,
                "predicted_entity_type": result.predicted_entity_type,
                "query_type_detected": result.query_type,
                "error_km": error_km,
                "matched_terms": "|".join(result.matched_terms[:8]),
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).sort_values(["query_type", "error_km"], ascending=[True, False])
    return frame.groupby("query_type", group_keys=False).head(limit_per_type)
