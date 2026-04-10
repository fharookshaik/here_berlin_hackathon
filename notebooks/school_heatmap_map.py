#!/usr/bin/env python3
"""Interactive Map Heatmap for School Locations"""

import pandas as pd
import folium
from folium.plugins import HeatMap

DATA_DIR = "/Users/fharook/Documents/Here_Hackathon/berlin_hackathon_data"
OUTPUT_DIR = "/Users/fharook/Documents/Here_Hackathon/derived_data"

school_poi = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_school_pointsofinterest.csv")
school_poi.columns = school_poi.columns.str.strip().str.lower()

# All education facilities
coords = school_poi[["latitude", "longitude"]].dropna().values.tolist()
print(f"Total locations: {len(coords)}")

center = [school_poi["latitude"].mean(), school_poi["longitude"].mean()]

m = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

HeatMap(coords, radius=15, blur=10, min_opacity=0.3).add_to(m)

folium.LayerControl().add_to(m)

m.save(f"{OUTPUT_DIR}/school_heatmap_map.html")
print(f"Saved: {OUTPUT_DIR}/school_heatmap_map.html")

# Schools only map
schools = school_poi[
    school_poi["suppliers"].str.contains("School", case=False, na=False)
]
school_coords = schools[["latitude", "longitude"]].dropna().values.tolist()
print(f"Schools only: {len(school_coords)}")

m2 = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")
HeatMap(
    school_coords,
    radius=15,
    blur=10,
    min_opacity=0.3,
    gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1: "red"},
).add_to(m2)
m2.save(f"{OUTPUT_DIR}/schools_only_heatmap_map.html")
print(f"Saved: {OUTPUT_DIR}/schools_only_heatmap_map.html")

# Combined with school zone speed signs
m3 = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

# Layer 1: Schools (blue heat)
HeatMap(school_coords, radius=12, blur=8, name="Schools").add_to(m3)

# Layer 2: SchoolZone speed signs
schoolzone = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_schoolzone_speedlimit_signs.csv")
schoolzone.columns = schoolzone.columns.str.strip().str.lower()
sz_coords = schoolzone[["pole_latitude", "pole_longitude"]].dropna().values.tolist()
print(f"SchoolZone speed signs: {len(sz_coords)}")

HeatMap(
    sz_coords,
    radius=15,
    blur=10,
    name="SchoolZone Speed Signs",
    gradient={0.2: "cyan", 0.4: "magenta", 0.6: "purple", 0.8: "darkblue", 1: "navy"},
).add_to(m3)

folium.LayerControl().add_to(m3)

m3.save(f"{OUTPUT_DIR}/combined_heatmap_map.html")
print(f"Saved: {OUTPUT_DIR}/combined_heatmap_map.html")

print("\nDone!")
