#!/usr/bin/env python3
"""Combined Heatmap - All datasets within road bounds"""

import pandas as pd
import folium
from folium.plugins import HeatMap
import re

DATA_DIR = "/Users/fharook/Documents/Here_Hackathon/berlin_hackathon_data"
OUTPUT_DIR = "/Users/fharook/Documents/Here_Hackathon/derived_data"

print("Loading datasets...")

# Load road geometry to get bounds
road_geo = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_road_geometry.csv")
road_geo.columns = road_geo.columns.str.strip().str.lower()


def get_bounds_from_geo(line):
    if pd.isna(line):
        return None, None, None, None
    coords = re.findall(r"([\d.]+)\s+([\d.]+)", str(line))
    if not coords:
        return None, None, None, None
    lons = [float(c[0]) for c in coords]
    lats = [float(c[1]) for c in coords]
    return min(lons), max(lons), min(lats), max(lats)


print("Calculating road geometry bounds...")
bounds_data = road_geo["link_geometry"].apply(get_bounds_from_geo)
lon_mins = [b[0] for b in bounds_data if b[0] is not None]
lon_maxs = [b[1] for b in bounds_data if b[1] is not None]
lat_mins = [b[2] for b in bounds_data if b[2] is not None]
lat_maxs = [b[3] for b in bounds_data if b[3] is not None]

road_lon_min, road_lon_max = min(lon_mins), max(lon_maxs)
road_lat_min, road_lat_max = min(lat_mins), max(lat_maxs)

print(
    f"Road bounds: {road_lon_min:.4f}-{road_lon_max:.4f}, {road_lat_min:.4f}-{road_lat_max:.4f}"
)

# Load all datasets
school_poi = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_school_pointsofinterest.csv")
school_poi.columns = school_poi.columns.str.strip().str.lower()

schoolzone = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_schoolzone_speedlimit_signs.csv")
schoolzone.columns = schoolzone.columns.str.strip().str.lower()

remaining = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_remaining_speedlimit_signs.csv")
remaining.columns = remaining.columns.str.strip().str.lower()


# Filter to road bounds
def filter_to_bounds(df, lon_col, lat_col):
    mask = (
        (df[lon_col] >= road_lon_min)
        & (df[lon_col] <= road_lon_max)
        & (df[lat_col] >= road_lat_min)
        & (df[lat_col] <= road_lat_max)
    )
    return df[mask][[lat_col, lon_col]].dropna().values.tolist()


schools_coords = filter_to_bounds(school_poi, "longitude", "latitude")
sz_coords = filter_to_bounds(schoolzone, "pole_longitude", "pole_latitude")
remaining_coords = filter_to_bounds(remaining, "longitude", "latitude")

print(f"\nWithin road bounds:")
print(f"  Schools/POIs: {len(schools_coords)}")
print(f"  SchoolZone Speed: {len(sz_coords)}")
print(f"  Remaining Speed: {len(remaining_coords)}")

center = [(road_lat_min + road_lat_max) / 2, (road_lon_min + road_lon_max) / 2]

# Create combined map with all layers
m = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

# Roads (sample) - base layer
road_sample = road_geo.sample(min(1500, len(road_geo)))
for _, row in road_sample.iterrows():
    if pd.notna(row["link_geometry"]):
        coords_list = re.findall(r"([\d.]+)\s+([\d.]+)", str(row["link_geometry"]))
        if len(coords_list) >= 2:
            path = [[float(c[1]), float(c[0])] for c in coords_list]
            folium.PolyLine(path, color="darkgray", weight=1.5, opacity=0.4).add_to(m)

# Layer 1: Remaining Speed Limits (blue heat)
HeatMap(
    remaining_coords,
    radius=10,
    blur=8,
    name="Remaining Speed Limits",
    gradient={0.2: "blue", 0.4: "cyan", 0.6: "lime", 0.8: "orange", 1: "darkblue"},
).add_to(m)

# Layer 2: SchoolZone Speed Signs (red heat)
HeatMap(
    sz_coords,
    radius=12,
    blur=10,
    name="SchoolZone Speed Signs",
    gradient={0.2: "pink", 0.4: "red", 0.6: "darkred", 0.8: "maroon", 1: "black"},
).add_to(m)

# Layer 3: Schools/POIs (green heat)
HeatMap(
    schools_coords,
    radius=10,
    blur=8,
    name="Schools/POIs",
    gradient={
        0.2: "lightgreen",
        0.4: "green",
        0.6: "darkgreen",
        0.8: "olive",
        1: "darkolivegreen",
    },
).add_to(m)

folium.LayerControl().add_to(m)

m.save(f"{OUTPUT_DIR}/combined_all_heatmap.html")
print(f"\nSaved: {OUTPUT_DIR}/combined_all_heatmap.html")

# Also create separate labeled version
m2 = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

# Roads
for _, row in road_sample.iterrows():
    if pd.notna(row["link_geometry"]):
        coords_list = re.findall(r"([\d.]+)\s+([\d.]+)", str(row["link_geometry"]))
        if len(coords_list) >= 2:
            path = [[float(c[1]), float(c[0])] for c in coords_list]
            folium.PolyLine(path, color="gray", weight=1, opacity=0.3).add_to(m2)

# Add markers for key locations
for lat, lon in schools_coords[:100]:
    folium.CircleMarker(
        [lat, lon], radius=3, color="green", fill=True, popup="School"
    ).add_to(m2)

for lat, lon in sz_coords:
    folium.CircleMarker(
        [lat, lon], radius=4, color="red", fill=True, popup="SchoolZone"
    ).add_to(m2)

for lat, lon in remaining_coords[:200]:
    folium.CircleMarker(
        [lat, lon], radius=2, color="blue", fill=True, popup="Speed Limit"
    ).add_to(m2)

folium.LayerControl().add_to(m2)

m2.save(f"{OUTPUT_DIR}/combined_all_markers.html")
print(f"Saved: {OUTPUT_DIR}/combined_all_markers.html")

print("\nDone!")
