#!/usr/bin/env python3
"""Interactive Map Heatmap - Road Geometry Bounded"""

import pandas as pd
import folium
from folium.plugins import HeatMap

DATA_DIR = "/Users/fharook/Documents/Here_Hackathon/berlin_hackathon_data"
OUTPUT_DIR = "/Users/fharook/Documents/Here_Hackathon/derived_data"

# Load road geometry to get bounds
road_geo = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_road_geometry.csv")
road_geo.columns = road_geo.columns.str.strip().str.lower()

import re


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

print(f"Road geometry bounds:")
print(f"  Longitude: {road_lon_min:.4f} to {road_lon_max:.4f}")
print(f"  Latitude: {road_lat_min:.4f} to {road_lat_max:.4f}")

# Filter schools to road bounds
school_poi = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_school_pointsofinterest.csv")
school_poi.columns = school_poi.columns.str.strip().str.lower()

in_bounds = (
    (school_poi["longitude"] >= road_lon_min)
    & (school_poi["longitude"] <= road_lon_max)
    & (school_poi["latitude"] >= road_lat_min)
    & (school_poi["latitude"] <= road_lat_max)
)

schools_filtered = school_poi[in_bounds]
coords = schools_filtered[["latitude", "longitude"]].dropna().values.tolist()

print(
    f"\nSchools in road area: {len(coords)} / {len(school_poi)} ({100 * len(coords) / len(school_poi):.1f}%)"
)

center = [schools_filtered["latitude"].mean(), schools_filtered["longitude"].mean()]

m = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

HeatMap(
    coords,
    radius=12,
    blur=10,
    min_opacity=0.4,
    gradient={0.2: "blue", 0.4: "cyan", 0.6: "lime", 0.8: "yellow", 1: "red"},
).add_to(m)

m.save(f"{OUTPUT_DIR}/school_heatmap_road_bounds.html")
print(f"\nSaved: {OUTPUT_DIR}/school_heatmap_road_bounds.html")

# Now add road network for context
from folium import plugins

m2 = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

# Add road network (sampled)
road_sample = road_geo.sample(min(2000, len(road_geo)))
for _, row in road_sample.iterrows():
    if pd.notna(row["link_geometry"]):
        coords_list = re.findall(r"([\d.]+)\s+([\d.]+)", str(row["link_geometry"]))
        if len(coords_list) >= 2:
            path = [[float(c[1]), float(c[0])] for c in coords_list]
            folium.PolyLine(path, color="gray", weight=1, opacity=0.3).add_to(m2)

# Add schools heatmap on top
HeatMap(
    coords,
    radius=10,
    blur=8,
    min_opacity=0.5,
    gradient={0.2: "blue", 0.4: "cyan", 0.6: "lime", 0.8: "yellow", 1: "red"},
).add_to(m2)

m2.save(f"{OUTPUT_DIR}/school_heatmap_with_roads.html")
print(f"Saved: {OUTPUT_DIR}/school_heatmap_with_roads.html")

print("\nDone!")
