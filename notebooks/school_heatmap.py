#!/usr/bin/env python3
"""School Location Heatmap"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.ndimage import gaussian_filter
except ImportError:

    def gaussian_filter(a, sigma):
        from scipy.ndimage import uniform_filter

        return uniform_filter(a, size=sigma)


DATA_DIR = "/Users/fharook/Documents/Here_Hackathon/berlin_hackathon_data"
OUTPUT_DIR = "/Users/fharook/Documents/Here_Hackathon/derived_data"

school_poi = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_school_pointsofinterest.csv")
school_poi.columns = school_poi.columns.str.strip().str.lower()

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Filter to schools only
schools = school_poi[
    school_poi["suppliers"].str.contains("School", case=False, na=False)
]
print(f"Total schools: {len(schools)}")

lon = schools["longitude"].values
lat = schools["latitude"].values

# 2D Histogram Heatmap
ax1 = axes[0]
h = ax1.hist2d(lon, lat, bins=40, cmap="YlOrRd")
plt.colorbar(h[3], ax=ax1, label="Count")
ax1.set_xlabel("Longitude")
ax1.set_ylabel("Latitude")
ax1.set_title("School Locations - 2D Histogram Heatmap", fontsize=14, fontweight="bold")

# Gaussian smoothed heatmap
ax2 = axes[1]
heatmap, xedges, yedges = np.histogram2d(lon, lat, bins=80)
heatmap_smooth = gaussian_filter(heatmap, sigma=2)
extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
im = ax2.imshow(
    heatmap_smooth.T, extent=extent, origin="lower", cmap="hot", aspect="auto"
)
plt.colorbar(im, ax=ax2, label="Density")
ax2.scatter(lon, lat, c="cyan", s=1, alpha=0.3, label="Schools")
ax2.set_xlabel("Longitude")
ax2.set_ylabel("Latitude")
ax2.set_title(
    "School Locations - Gaussian Smoothed Heatmap", fontsize=14, fontweight="bold"
)

# Add center mark
ax2.axvline(np.mean(lon), color="white", linestyle="--", alpha=0.5)
ax2.axhline(np.mean(lat), color="white", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/school_heatmap.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR}/school_heatmap.png")

# Separate by type
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

types = [
    ("School", "Schools"),
    ("Kindergarten", "Kindergartens"),
    ("Primary School", "Primary Schools"),
    ("Grundschule", "Grundschulen"),
]

for ax, (pattern, title) in zip(axes.flat, types):
    subset = school_poi[
        school_poi["suppliers"].str.contains(pattern, case=False, na=False)
    ]
    lon_s = subset["longitude"].values
    lat_s = subset["latitude"].values

    h = ax.hist2d(lon_s, lat_s, bins=30, cmap="plasma")
    plt.colorbar(h[3], ax=ax, label="Count")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{title} (n={len(subset):,})", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/school_types_heatmap.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR}/school_types_heatmap.png")

print("\nDone!")
