import csv
import json
import math
from re import findall

RADIUS_METERS = 500
EARTH_RADIUS = 6371000


def haversine(lon1, lat1, lon2, lat2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS * math.asin(math.sqrt(a))


def parse_linestring(geom):
    coords = findall(r"([\d.]+)\s+([\d.]+)", geom)
    return [(float(c[0]), float(c[1])) for c in coords]


def load_csv_dicts(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        return [dict(row) for row in reader]


def to_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def filter_roads_in_radius(roads, school_lon, school_lat, radius):
    filtered = []
    for road in roads:
        geom = road.get("link_geometry") or road.get("link_geometry")
        if not geom:
            continue
        coords = parse_linestring(geom)
        if not coords:
            continue
        for lon, lat in coords:
            if haversine(school_lon, school_lat, lon, lat) <= radius:
                filtered.append(road)
                break
    return filtered


def filter_points_in_radius(
    points,
    school_lon,
    school_lat,
    radius,
    lon_key="pole_longitude",
    lat_key="pole_latitude",
):
    filtered = []
    for point in points:
        lon = to_float(point.get(lon_key))
        lat = to_float(point.get(lat_key))
        if lon is None or lat is None:
            continue
        if haversine(school_lon, school_lat, lon, lat) <= radius:
            filtered.append(point)
    return filtered


def find_sample_school(schools):
    for school in schools:
        name = school.get("suppliers", "")
        if "School" in name:
            return school
    return schools[0] if schools else None


def find_valid_school_samples(
    schools, roads, schoolzone_signs, remaining_signs, radius, sample_count
):
    samples = []
    for school in schools:
        if len(samples) >= sample_count:
            break

        school_lon = to_float(school.get("longitude"))
        school_lat = to_float(school.get("latitude"))
        if school_lon is None or school_lat is None:
            continue

        nearby_roads = filter_roads_in_radius(roads, school_lon, school_lat, radius)
        nearby_schoolzone_signs = filter_points_in_radius(
            schoolzone_signs, school_lon, school_lat, radius
        )
        nearby_remaining_signs = filter_points_in_radius(
            remaining_signs,
            school_lon,
            school_lat,
            radius,
            lon_key="longitude",
            lat_key="latitude",
        )
        remaining_end_signs = [
            sign
            for sign in nearby_remaining_signs
            if sign.get("speedlimit_gfrgroup", "").startswith("End")
        ]

        if nearby_roads and nearby_schoolzone_signs and remaining_end_signs:
            samples.append(
                {
                    "school": school,
                    "nearby_roads": nearby_roads,
                    "schoolzone_speedlimit_signs": nearby_schoolzone_signs,
                    "remaining_speedlimit_end_signs": remaining_end_signs,
                }
            )

    return samples


def extract_school_samples(
    school_pois_path="berlin_hackathon_data/PotsdamBerlin_school_pointsofinterest.csv",
    road_geometry_path="berlin_hackathon_data/PotsdamBerlin_road_geometry.csv",
    schoolzone_signs_path="berlin_hackathon_data/PotsdamBerlin_schoolzone_speedlimit_signs.csv",
    remaining_signs_path="berlin_hackathon_data/PotsdamBerlin_remaining_speedlimit_signs.csv",
    radius_meters=RADIUS_METERS,
    sample_count=None,
):
    schools = load_csv_dicts(school_pois_path)
    roads = load_csv_dicts(road_geometry_path)
    schoolzone_signs = load_csv_dicts(schoolzone_signs_path)
    remaining_signs = load_csv_dicts(remaining_signs_path)

    samples = find_valid_school_samples(
        schools,
        roads,
        schoolzone_signs,
        remaining_signs,
        radius_meters,
        sample_count or len(schools),
    )
    if not samples:
        raise ValueError(
            "No valid school samples found with nearby roads and signboards."
        )

    return samples


def build_geojson_feature(feature_type, geometry, properties):
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {
            "feature_type": feature_type,
            **properties,
        },
    }


def build_geojson_from_samples(samples):
    features = []

    for sample_index, sample in enumerate(samples):
        school = sample["school"]
        school_lon = to_float(school.get("longitude"))
        school_lat = to_float(school.get("latitude"))
        school_props = {
            "sample_index": sample_index,
            "sample_label": school.get("suppliers"),
            "source": "school_point",
        }
        features.append(
            build_geojson_feature(
                "school",
                {
                    "type": "Point",
                    "coordinates": [school_lon, school_lat],
                },
                school_props,
            )
        )

        for road in sample["nearby_roads"]:
            coords = parse_linestring(road.get("link_geometry", ""))
            if not coords:
                continue
            road_props = {
                "sample_index": sample_index,
                "source": "road",
                "road_name": road.get("road_name"),
                "travel_direction": road.get("travel_direction"),
                "average_speed": road.get("average_speed"),
                "road_id": road.get("id"),
            }
            features.append(
                build_geojson_feature(
                    "road",
                    {
                        "type": "LineString",
                        "coordinates": coords,
                    },
                    road_props,
                )
            )

        for sign in sample["schoolzone_speedlimit_signs"]:
            lon = to_float(sign.get("pole_longitude"))
            lat = to_float(sign.get("pole_latitude"))
            if lon is None or lat is None:
                continue
            sign_props = {
                "sample_index": sample_index,
                "source": "schoolzone_speedlimit_sign",
                "speedlimit_gfrgroup": sign.get("speedlimit_gfrgroup"),
                "schoolzone_gfrgroup": sign.get("schoolzone_gfrgroup"),
                "pole_bearing": sign.get("pole_bearing"),
            }
            features.append(
                build_geojson_feature(
                    "schoolzone_speedlimit_sign",
                    {
                        "type": "Point",
                        "coordinates": [lon, lat],
                    },
                    sign_props,
                )
            )

        for sign in sample["remaining_speedlimit_end_signs"]:
            lon = to_float(sign.get("longitude"))
            lat = to_float(sign.get("latitude"))
            if lon is None or lat is None:
                continue
            sign_props = {
                "sample_index": sample_index,
                "source": "remaining_speedlimit_end_sign",
                "speedlimit_gfrgroup": sign.get("speedlimit_gfrgroup"),
                "supplemental_gfrgroup": sign.get("supplemental_gfrgroup"),
                "bearing": sign.get("bearing"),
            }
            features.append(
                build_geojson_feature(
                    "remaining_speedlimit_end_sign",
                    {
                        "type": "Point",
                        "coordinates": [lon, lat],
                    },
                    sign_props,
                )
            )

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def main():
    samples = extract_school_samples()
    geojson = build_geojson_from_samples(samples)
    output_path = "derived_data/sample_school_contexts.geojson"
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(geojson, fh, ensure_ascii=False, indent=2)

    print(f"Wrote {output_path} with {len(samples)} school samples.")


if __name__ == "__main__":
    main()
