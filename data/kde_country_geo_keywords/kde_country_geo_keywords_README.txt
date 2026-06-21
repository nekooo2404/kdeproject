KDE Country Geo Keywords Dataset 2026
Format: CSV UTF-8 with BOM.
Delimiter inside list cells: pipe symbol |
Granularity: 1 row per ISO country/territory plus Kosovo (XK), 250 rows total.

Recommended KDE fields:
- country_lat, country_lng: country-level centroid-like coordinates from countryinfo where available.
- capital_lat, capital_lng: capital coordinates where available.
- all_kde_keywords / all_kde_keywords_ascii: combined keyword field for text matching before KDE scoring.
- city_keywords: capital + curated major cities + available admin area names.
- admin_area_keywords: states/provinces/regions from countryinfo where available.
- food_specialty_keywords, landmark_keywords: curated keyword seeds; not an exhaustive official list.
- weather_profile, weather_keywords: broad climate/weather descriptors; not live weather.

Note: For production-grade exhaustive city/town matching, combine this file with a dedicated world-cities database such as SimpleMaps or GeoNames.
