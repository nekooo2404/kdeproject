# LocKDE + IGR Tweet Location Demo

This project follows `loc_kde_tweet_location.md` and `KDE.md` using the local `kde_country_geo_keywords` dataset.

Defense report: `reports/bao_cao_bao_ve_do_an.md`.

Formula report: `reports/bao_cao_tong_hop_cong_thuc.md`.

Implemented pipeline:

1. Load geotagged country keyword rows, GeoNames city/landmark rows, and optional OSM cache rows from `data/` as `x = <t_x, l_x>`.
2. Tokenize unigrams and candidate bigrams.
3. Build grid cells `C` from country-level coordinates.
4. Compute entropy, Information Gain, and Information Gain Ratio.
5. Compute Scott bandwidth `h_Scott(t) = |X_t|^-1/6`.
6. Compute locality-adapted bandwidth `h_IGR(t) = h_Scott(t) * (1 - IGR(t) + lambda)` or the optional exponential variant.
7. Apply weak-label confidence by keyword source field to reduce dependence on true geotags.
8. Estimate weighted Gaussian KDE with Haversine distance in kilometers and normalize `p_t(c)` over cells.
9. Extract candidate bigrams, compute Ripley's K, and select spatial bigrams by top-K or optional Monte Carlo SCoP confidence bands.
10. Evaluate on a real holdout split that excludes direct country/capital/ISO identity docs from test where possible.
11. Generate `data/tweets_test.csv` with query types: city, landmark, food, weather, admin area.
12. Predict hierarchically at region, subregion, and country cell level.
13. Use KDE extrapolation to return a weighted coordinate beyond a single grid-cell centroid.
14. Use gazetteer-style NER plus hashed contextual embeddings for hybrid term weights.
15. Predict with `p(c|x) = sum_t w_t * p_t(c)` or optional product scoring where `w_t` combines IGR, TF-IDF, weak confidence, entity type prior, exact phrase boost, and context similarity.
16. Apply an exact phrase scorer and query-type router for city/landmark/admin phrases before KDE fallback, so phrase matches such as `Eiffel Tower` are stronger than loose unigrams.
17. Save `schema_version`, `config_hash`, `data_hash`, GeoNames cache hash, and OSM cache hash in model artifacts.
18. Return multi-level prediction: country cell, optional city/landmark/admin entity coordinate, and KDE extrapolated coordinate.
19. Render marker and heatmap with Streamlit + Folium.
20. Support Streamlit CSV upload for batch tweet prediction with optional true lat/lng/cell metrics.
21. Show selected SCoP bigrams and per-feature KDE heatmaps for interpretability.

Code organization:

- `utils.py`: backward-compatible implementation core.
- `config.py`: config/hash facade.
- `data_loader.py`: country keyword, GeoNames cache, split, synthetic tweet loaders.
- `features.py`: token, context, IGR, SCoP feature helpers.
- `kde.py`: distance, grid, KDE, extrapolation helpers.
- `model.py`: training and prediction facade.
- `evaluation.py`: holdout, CV, synthetic, and confusion-report facade.

## Run

```powershell
pip install -r requirements.txt
python train.py --no-context-leakage
python train.py --compare --write-tweets-test --no-context-leakage
python evaluate.py --synthetic --no-context-leakage
python evaluate.py --synthetic --no-context-leakage --confusion-output reports\query_type_confusion.csv
python evaluate.py --folds 5 --no-context-leakage
python tune.py --no-context-leakage --output reports\tuning_results.csv
python predict.py "coffee near Eiffel Tower and Paris old town"
python validate.py --no-context-leakage
streamlit run app.py
```

`config.yaml` controls lambda, SCoP, base bandwidth in km, bandwidth formula, smoothing epsilon, prediction-combination formula, holdout split, weak-label weights, entity priors, query-type routing weights, stopwords, leakage behavior, exact phrase boost, GeoNames/OSM cache limits, and optional embedding/NER backends.

GeoNames is read from `data/allCountries.txt` and cached to `data/geonames_features.csv`; the training path reads the cache after it exists. Optional OSM data must be extracted offline into `data/osm_features.csv`; the Streamlit app and training code never read `.osm.pbf` directly.

OSM cache workflow:

```powershell
python osm_extract.py data\europe-latest.osm.pbf --output data\osm_features.csv --max-features 200000
```

For country-level extracts, pass `--country-code FR` or another ISO2 fallback when OSM objects do not carry country tags. The extractor keeps POI/landmark/street/station tags such as `tourism=attraction|museum|gallery|viewpoint`, `historic=*`, `amenity=place_of_worship|theatre|university|hospital`, `railway=station`, `aeroway=aerodrome`, `shop=mall`, `leisure=stadium|park`, named roads, and administrative boundaries.

`train.py` writes both `models/model.pkl` and a hash-specific `models/model_<config_hash>.pkl`; `predict.py` and the Streamlit app retrain when schema/config compatibility does not match.

The full grid search was run with:

```powershell
python tune.py --no-context-leakage --output reports\tuning_results.csv
```

The current `config.yaml` uses the best holdout MED setting from that run while keeping SCoP enabled: `base_bandwidth_km=1500`, `lambda_value=0.20`, and `scop_top_bigrams=25`.

## Formula Traceability

- `utils.entropy`, `utils.compute_igr`: `H(C)`, `H(C|t)`, `IG(t)`, and `IGR(t)`.
- `utils.scott_bandwidth`, `utils.locality_adapted_bandwidth`: Scott's rule and the default adaptive bandwidth `h_IGR(t) = h_Scott(t) * (1 - IGR(t) + lambda)`. The optional formula is `h_IGR(t) = h_Scott(t) * exp(-alpha * IGR(t)) + lambda`.
- `utils.kde_density_at_cells`: Gaussian KDE over latitude/longitude using Haversine kilometers, then normalized into `p_t(c)`. Additive smoothing follows `p'_t(c) = (p_t(c) + epsilon) / sum_c(p_t(c) + epsilon)`.
- `utils.ripley_k`, `utils.select_scop_bigrams`: SCoP feature selection. `top_k` extracts bigrams, computes Ripley's K, and keeps the strongest spatial bigrams. `monte_carlo` samples from the parent unigram distribution, builds a confidence band, then selects attraction or repulsion bigrams outside the band.
- `utils.detect_query_type`, `utils.hybrid_term_weight`: route queries into city, landmark, admin area, food, weather, country, or general; then apply `w_t = IGR(t) * IDF(t) * weak_conf(t) * entity_bonus(t) * context_bonus(t) * exact_phrase_bonus(t)`, where IDF reduces globally common terms.
- `utils.combine_term_cell_scores`, `utils.predict_location`: default `p(c|x) = sum_t w_t * p_t(c)`. Optional product mode uses `p(c|x) = product_t [p'_t(c)]^w_t`, then normalizes and chooses `argmax_c p(c|x)`.
- `utils.evaluate_documents`: MED, Accuracy, Acc@n, extrapolated Acc@n, entity-coordinate Acc@n, and weighted Acc@n.

## Streamlit Workflow

- Input single tweet with `st.text_area`, tune model parameters and formula variants with sliders/select boxes, then run prediction with `st.button`.
- Upload a tweet CSV in the batch panel, select the text/geotag/cell columns, and run limited-row batch prediction so the web UI does not freeze on large files.
- Inspect the red predicted-cell marker, blue KDE-extrapolated marker, probability heatmap, top cells, contributing terms, exact phrase matches, and selected SCoP bigrams.
- If an exact city/landmark/admin entity is matched, inspect the green entity marker and entity coordinate output.
- If uploaded rows include true latitude/longitude, the batch table reports centroid and extrapolated errors; if rows include a true cell, it reports cell correctness.

## Validation Gate

```powershell
python validate.py --no-context-leakage --min-city-acc500 0.30 --max-landmark-med-km 3500
```

The gate trains with the current config, evaluates query-type synthetic tweets, writes `reports/query_type_confusion.csv`, runs `pytest`, and fails if city Acc@500 or landmark entity MED crosses the configured thresholds.

## Test

```powershell
pytest
python -m py_compile app.py train.py predict.py utils.py evaluate.py tune.py config.py data_loader.py features.py kde.py model.py evaluation.py
python -m py_compile validate.py osm_extract.py
```

## References

1. O. Ozdikis, H. Ramampiaro, K. Nørvåg, *Locality-adapted kernel densities of term co-occurrences for location prediction of tweets*, Information Processing & Management, 2019. https://www.sciencedirect.com/science/article/abs/pii/S0306457318309063
2. Streamlit documentation: https://docs.streamlit.io/
3. SciPy KDE: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html
4. Folium + Streamlit: https://pypi.org/project/streamlit-folium/
