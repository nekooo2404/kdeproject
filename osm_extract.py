from __future__ import annotations

"""Offline OSM .pbf extractor for LocKDE entity cache.

This script is intentionally separate from train/app. It may scan huge .osm.pbf files,
then writes a small CSV cache consumed by the normal training pipeline.
"""

import argparse
from pathlib import Path

from utils import write_osm_feature_cache


TOURISM_VALUES = {"attraction", "museum", "gallery", "viewpoint"}
AMENITY_VALUES = {"place_of_worship", "theatre", "university", "hospital"}
LEISURE_VALUES = {"stadium", "park"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract OSM POI/street/station features into data/osm_features.csv.")
    parser.add_argument("pbf", nargs="+", type=Path, help="Input .osm.pbf file(s).")
    parser.add_argument("--output", type=Path, default=Path("data/osm_features.csv"))
    parser.add_argument("--country-code", default="", help="Fallback ISO2 when a region extract has one country.")
    parser.add_argument("--max-features", type=int, default=200000)
    return parser.parse_args()


def first_present(tags, names: list[str]) -> str:
    for name in names:
        value = tags.get(name)
        if value:
            return str(value)
    return ""


def classify_feature(tags) -> tuple[str, str, str, str] | None:
    tourism = tags.get("tourism")
    if tourism in TOURISM_VALUES:
        return "osm_landmark", "landmark", "tourism", tourism
    historic = tags.get("historic")
    if historic:
        return "osm_landmark", "landmark", "historic", historic
    amenity = tags.get("amenity")
    if amenity in AMENITY_VALUES:
        return "osm_landmark", "landmark", "amenity", amenity
    if tags.get("building") == "train_station" or tags.get("railway") == "station":
        return "osm_station", "landmark", "station", tags.get("railway") or tags.get("building")
    aeroway = tags.get("aeroway")
    if aeroway == "aerodrome":
        return "osm_station", "landmark", "aeroway", aeroway
    if tags.get("shop") == "mall":
        return "osm_landmark", "landmark", "shop", "mall"
    leisure = tags.get("leisure")
    if leisure in LEISURE_VALUES:
        return "osm_landmark", "landmark", "leisure", leisure
    highway = tags.get("highway")
    if highway and tags.get("name"):
        return "osm_street", "admin_area", "highway", highway
    place = tags.get("place")
    if place in {"city", "town", "village", "suburb", "neighbourhood"}:
        return "osm_city", "city", "place", place
    boundary = tags.get("boundary")
    if boundary == "administrative" and tags.get("name"):
        return "osm_admin_area", "admin_area", "boundary", boundary
    return None


def object_center(osm_object) -> tuple[float, float] | None:
    if hasattr(osm_object, "location") and osm_object.location.valid():
        return float(osm_object.location.lat), float(osm_object.location.lon)
    if hasattr(osm_object, "nodes"):
        coordinates = []
        for node in osm_object.nodes:
            try:
                if node.location.valid():
                    coordinates.append((float(node.location.lat), float(node.location.lon)))
            except Exception:
                continue
        if coordinates:
            return (
                sum(lat for lat, _ in coordinates) / len(coordinates),
                sum(lng for _, lng in coordinates) / len(coordinates),
            )
    try:
        center = osm_object.center()
        return float(center.lat), float(center.lon)
    except Exception:
        return None


def extract_with_osmium(paths: list[Path], output: Path, fallback_country_code: str, max_features: int) -> Path:
    try:
        import osmium  # type: ignore
    except Exception as exc:
        raise RuntimeError("pyosmium is required to parse .osm.pbf. Install osmium/pyosmium or provide data/osm_features.csv manually.") from exc

    rows: list[dict[str, object]] = []

    class Handler(osmium.SimpleHandler):  # type: ignore[misc]
        def _handle(self, obj, osm_type: str) -> None:
            if max_features > 0 and len(rows) >= max_features:
                return
            tags = obj.tags
            classification = classify_feature(tags)
            if classification is None:
                return
            name = first_present(tags, ["name", "name:en", "official_name", "short_name"])
            if not name:
                return
            center = object_center(obj)
            if center is None:
                return
            source_field, entity_type, tag_key, tag_value = classification
            country_code = first_present(tags, ["ISO3166-1:alpha2", "is_in:country_code", "addr:country"]).upper() or fallback_country_code.upper()
            if not country_code:
                return
            rows.append(
                {
                    "osm_id": f"{osm_type}/{obj.id}",
                    "osm_type": osm_type,
                    "source_field": source_field,
                    "entity_type": entity_type,
                    "name": name,
                    "name_en": tags.get("name:en", ""),
                    "alt_name": tags.get("alt_name", ""),
                    "official_name": tags.get("official_name", ""),
                    "short_name": tags.get("short_name", ""),
                    "lat": center[0],
                    "lng": center[1],
                    "country_code": country_code,
                    "tag_key": tag_key,
                    "tag_value": tag_value,
                }
            )

        def node(self, node) -> None:
            self._handle(node, "node")

        def way(self, way) -> None:
            self._handle(way, "way")

        def relation(self, relation) -> None:
            self._handle(relation, "relation")

    handler = Handler()
    for path in paths:
        handler.apply_file(str(path), locations=True)
        if max_features > 0 and len(rows) >= max_features:
            break
    return write_osm_feature_cache(rows, output)


def main() -> None:
    args = parse_args()
    output = extract_with_osmium(args.pbf, args.output, args.country_code, args.max_features)
    print(f"wrote OSM feature cache to {output}")


if __name__ == "__main__":
    main()
