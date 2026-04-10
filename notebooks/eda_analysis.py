#!/usr/bin/env python3
"""
Comprehensive EDA for HERE Berlin Hackathon Data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import json
import os
from collections import Counter
from datetime import datetime

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")

DATA_DIR = "/Users/fharook/Documents/Here_Hackathon/berlin_hackathon_data"
OUTPUT_DIR = "/Users/fharook/Documents/Here_Hackathon/derived_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_all_data():
    """Load all CSV datasets"""
    print("Loading datasets...")

    # School POI
    school_poi = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_school_pointsofinterest.csv")
    school_poi.columns = school_poi.columns.str.strip().str.lower()

    # SchoolZone SpeedLimit
    schoolzone_speed = pd.read_csv(
        f"{DATA_DIR}/PotsdamBerlin_schoolzone_speedlimit_signs.csv"
    )
    schoolzone_speed.columns = schoolzone_speed.columns.str.strip().str.lower()

    # Remaining SpeedLimit
    remaining_speed = pd.read_csv(
        f"{DATA_DIR}/PotsdamBerlin_remaining_speedlimit_signs.csv"
    )
    remaining_speed.columns = remaining_speed.columns.str.strip().str.lower()

    # Road Geometry
    road_geometry = pd.read_csv(f"{DATA_DIR}/PotsdamBerlin_road_geometry.csv")
    road_geometry.columns = road_geometry.columns.str.strip().str.lower()

    print(f"  School POI: {len(school_poi):,} records")
    print(f"  SchoolZone SpeedLimit: {len(schoolzone_speed):,} records")
    print(f"  Remaining SpeedLimit: {len(remaining_speed):,} records")
    print(f"  Road Geometry: {len(road_geometry):,} records")

    return school_poi, schoolzone_speed, remaining_speed, road_geometry


def extract_speed_limit(x):
    """Extract numeric speed from gfrgroup string"""
    if pd.isna(x):
        return None
    match = re.search(r"V(\d+)", str(x))
    return int(match.group(1)) if match else None


def parse_linestring(line):
    """Parse LINESTRING to get coordinates and calculate length"""
    if pd.isna(line):
        return None, 0
    coords = re.findall(r"([\d.]+)\s+([\d.]+)", str(line))
    if len(coords) < 2:
        return [], 0
    points = [(float(c[0]), float(c[1])) for c in coords]
    length = sum(
        np.sqrt(
            (points[i + 1][0] - points[i][0]) ** 2
            + (points[i + 1][1] - points[i][1]) ** 2
        )
        for i in range(len(points) - 1)
    )
    return points, length


def analyze_school_poi(school_poi):
    """EDA for School POI data"""
    print("\n" + "=" * 60)
    print("SCHOOL POI ANALYSIS")
    print("=" * 60)

    df = school_poi.copy()

    # POI Type Analysis
    df["primary_type"] = df["suppliers"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown"
    )
    type_counts = df["primary_type"].value_counts()

    print("\nPOI Types:")
    for ptype, count in type_counts.items():
        print(f"  {ptype}: {count:,}")

    # All types (split by comma)
    all_types = []
    for s in df["suppliers"].dropna():
        all_types.extend([t.strip() for t in str(s).split(",")])
    type_counter = Counter(all_types)
    print("\nAll POI Categories:")
    for cat, count in type_counter.most_common(10):
        print(f"  {cat}: {count:,}")

    # Geographic stats
    print(f"\nGeographic Coverage:")
    print(f"  Longitude: {df['longitude'].min():.4f} to {df['longitude'].max():.4f}")
    print(f"  Latitude: {df['latitude'].min():.4f} to {df['latitude'].max():.4f}")
    print(f"  Center: ({df['longitude'].mean():.4f}, {df['latitude'].mean():.4f})")

    return type_counts, type_counter, df


def analyze_schoolzone_speed(schoolzone_speed):
    """EDA for SchoolZone Speed Limit Signs"""
    print("\n" + "=" * 60)
    print("SCHOOLZONE SPEED LIMIT ANALYSIS")
    print("=" * 60)

    df = schoolzone_speed.copy()

    # Extract speed limits
    df["speed_limit"] = df["speedlimit_gfrgroup"].apply(extract_speed_limit)

    # Speed limit distribution
    speed_counts = df["speed_limit"].value_counts().sort_index()
    print("\nSpeed Limit Distribution:")
    for speed, count in speed_counts.items():
        print(f"  V{speed}: {count:,} signs")

    # School zones
    zone_counts = df["schoolzone_gfrgroup"].value_counts()
    print("\nSchool Zone Types:")
    for zone, count in zone_counts.items():
        print(f"  {zone}: {count:,}")

    # Supplemental signs
    supp_counts = df["supplemental_gfrgroup"].value_counts(dropna=False)
    print("\nSupplemental Signs:")
    for supp, count in supp_counts.items():
        print(f"  {supp}: {count:,}")

    # Temporal analysis
    df["weekof"] = pd.to_datetime(df["weekof"])
    temporal = df.groupby(df["weekof"].dt.to_period("M")).size()
    print(f"\nTemporal Coverage:")
    print(f"  Start: {df['weekof'].min()}")
    print(f"  End: {df['weekof'].max()}")

    # Detection statistics
    print(f"\nDetection Statistics:")
    print(f"  Min detections: {df['ndetections'].min()}")
    print(f"  Max detections: {df['ndetections'].max()}")
    print(f"  Mean detections: {df['ndetections'].mean():.1f}")
    print(f"  Median detections: {df['ndetections'].median():.1f}")

    # Geographic stats
    print(f"\nGeographic Coverage:")
    print(
        f"  Longitude: {df['pole_longitude'].min():.4f} to {df['pole_longitude'].max():.4f}"
    )
    print(
        f"  Latitude: {df['pole_latitude'].min():.4f} to {df['pole_latitude'].max():.4f}"
    )

    return df


def analyze_remaining_speed(remaining_speed):
    """EDA for Remaining Speed Limit Signs"""
    print("\n" + "=" * 60)
    print("REMAINING SPEED LIMIT ANALYSIS")
    print("=" * 60)

    df = remaining_speed.copy()

    # Extract speed limits
    df["speed_limit"] = df["speedlimit_gfrgroup"].apply(extract_speed_limit)

    # Sign type analysis
    df["sign_type"] = df["speedlimit_gfrgroup"].apply(
        lambda x: (
            "Start"
            if "Start" in str(x)
            else ("End" if "End" in str(x) else "Zone")
            if pd.notna(x)
            else "Unknown"
        )
    )
    sign_type_counts = df["sign_type"].value_counts()
    print("\nSign Type Distribution:")
    for stype, count in sign_type_counts.items():
        print(f"  {stype}: {count:,}")

    # Speed limit distribution
    speed_counts = df["speed_limit"].value_counts().sort_index()
    print("\nSpeed Limit Distribution:")
    for speed, count in speed_counts.items():
        if speed:
            print(f"  V{speed}: {count:,} signs")

    # Supplemental signs
    supp_counts = df["supplemental_gfrgroup"].value_counts(dropna=False)
    print("\nSupplemental Signs (Top 10):")
    for supp, count in supp_counts.head(10).items():
        print(f"  {supp}: {count:,}")

    # Detection statistics
    print(f"\nDetection Statistics:")
    print(f"  Min detections: {df['ndetections'].min()}")
    print(f"  Max detections: {df['ndetections'].max()}")
    print(f"  Mean detections: {df['ndetections'].mean():.1f}")

    return df


def analyze_road_geometry(road_geometry):
    """EDA for Road Geometry"""
    print("\n" + "=" * 60)
    print("ROAD GEOMETRY ANALYSIS")
    print("=" * 60)

    df = road_geometry.copy()

    print(f"\nTotal road segments: {len(df):,}")

    # Parse geometries
    print("Calculating road lengths...")
    df["parsed"] = df["link_geometry"].apply(parse_linestring)
    df["points"] = df["parsed"].apply(lambda x: x[0])
    df["length"] = df["parsed"].apply(lambda x: x[1])
    df["num_points"] = df["points"].apply(len)

    # Length statistics
    print(f"\nRoad Segment Lengths:")
    print(f"  Min: {df['length'].min():.6f}")
    print(f"  Max: {df['length'].max():.6f}")
    print(f"  Mean: {df['length'].mean():.6f}")
    print(f"  Median: {df['length'].median():.6f}")

    # Points per segment
    print(f"\nPoints per Segment:")
    print(f"  Min: {df['num_points'].min()}")
    print(f"  Max: {df['num_points'].max()}")
    print(f"  Mean: {df['num_points'].mean():.1f}")

    # Travel direction
    dir_counts = df["travel_direction"].value_counts()
    print("\nTravel Direction:")
    for direction, count in dir_counts.items():
        print(f"  {direction}: {count:,}")

    # Road names
    named_roads = df[df["road_name"].notna() & (df["road_name"] != "")]
    print(
        f"\nNamed Roads: {len(named_roads):,} / {len(df):,} ({100 * len(named_roads) / len(df):.1f}%)"
    )

    # Top road names
    road_name_counts = named_roads["road_name"].value_counts().head(15)
    print("\nTop Road Names:")
    for name, count in road_name_counts.items():
        print(f"  {name}: {count:,}")

    # Average speed
    speed_df = df[df["average_speed"].notna()]
    print(f"\nAverage Speed ({len(speed_df):,} records with data):")
    print(f"  Min: {speed_df['average_speed'].min()}")
    print(f"  Max: {speed_df['average_speed'].max()}")
    print(f"  Mean: {speed_df['average_speed'].mean():.2f}")
    print(f"  Median: {speed_df['average_speed'].median():.2f}")

    return df


def analyze_mapillary_images():
    """Analyze Mapillary images from filenames"""
    print("\n" + "=" * 60)
    print("MAPILLARY IMAGES ANALYSIS")
    print("=" * 60)

    img_dir = f"{DATA_DIR}/mapillary_images"
    images = os.listdir(img_dir)

    print(f"\nTotal images: {len(images):,}")

    # Parse metadata from filenames
    years = []
    months = []
    lats = []
    lons = []

    for img in images:
        match = re.search(r"_(\d{4})(\d{2})(\d{2})_", img)
        if match:
            year, month, _ = match.groups()
            years.append(int(year))
            months.append(int(month))

        lat_match = re.search(r"lat([-\d.]+)", img)
        lon_match = re.search(r"lon([-\d.]+)", img)
        if lat_match:
            try:
                lats.append(float(lat_match.group(1).rstrip(".")))
            except:
                pass
        if lon_match:
            try:
                lons.append(float(lon_match.group(1).rstrip(".")))
            except:
                pass

    year_counts = Counter(years)
    print("\nImages by Year:")
    for year in sorted(year_counts.keys()):
        print(f"  {year}: {year_counts[year]:,}")

    print(f"\nGeographic Coverage:")
    if lats and lons:
        print(f"  Latitude: {min(lats):.4f} to {max(lats):.4f}")
        print(f"  Longitude: {min(lons):.4f} to {max(lons):.4f}")
        print(f"  Center: ({np.mean(lons):.4f}, {np.mean(lats):.4f})")

    return year_counts, lats, lons, images


def create_visualizations(school_poi, schoolzone_speed, remaining_speed, road_geometry):
    """Create all plots"""
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS")
    print("=" * 60)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # 1. School POI Type Distribution
    ax1 = axes[0, 0]
    school_poi["primary_type"] = school_poi["suppliers"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown"
    )
    type_counts = school_poi["primary_type"].value_counts()
    colors = plt.cm.Set2(range(len(type_counts)))
    bars = ax1.barh(type_counts.index, type_counts.values, color=colors)
    ax1.set_xlabel("Count")
    ax1.set_title(
        "School POI: Primary Type Distribution", fontsize=12, fontweight="bold"
    )
    for bar, count in zip(bars, type_counts.values):
        ax1.text(
            count + 50, bar.get_y() + bar.get_height() / 2, f"{count:,}", va="center"
        )

    # 2. Speed Limit Distribution - SchoolZone
    ax2 = axes[0, 1]
    schoolzone_speed["speed_limit"] = schoolzone_speed["speedlimit_gfrgroup"].apply(
        extract_speed_limit
    )
    speed_dist = schoolzone_speed["speed_limit"].value_counts().sort_index()
    speed_labels = [f"V{s}" for s in speed_dist.index]
    colors2 = [
        "#e74c3c" if s <= 20 else "#f39c12" if s == 30 else "#27ae60"
        for s in speed_dist.index
    ]
    bars2 = ax2.bar(speed_labels, speed_dist.values, color=colors2, edgecolor="black")
    ax2.set_xlabel("Speed Limit")
    ax2.set_ylabel("Count")
    ax2.set_title("SchoolZone Speed Limit Distribution", fontsize=12, fontweight="bold")
    for bar, count in zip(bars2, speed_dist.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, count + 2, f"{count}", ha="center")

    # 3. Remaining Speed Limit Types
    ax3 = axes[1, 0]
    remaining_speed["sign_type"] = remaining_speed["speedlimit_gfrgroup"].apply(
        lambda x: (
            "End"
            if "End" in str(x)
            else ("Start" if "Start" in str(x) else "Zone/Limit")
            if pd.notna(x)
            else "Unknown"
        )
    )
    sign_type_dist = remaining_speed["sign_type"].value_counts()
    colors3 = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]
    wedges, texts, autotexts = ax3.pie(
        sign_type_dist.values,
        labels=sign_type_dist.index,
        autopct="%1.1f%%",
        colors=colors3[: len(sign_type_dist)],
        explode=[0.02] * len(sign_type_dist),
    )
    ax3.set_title("Remaining Speed Limit: Sign Types", fontsize=12, fontweight="bold")

    # 4. Road Average Speed Distribution
    ax4 = axes[1, 1]
    speed_data = road_geometry["average_speed"].dropna()
    ax4.hist(speed_data, bins=50, color="#3498db", edgecolor="black", alpha=0.7)
    ax4.axvline(
        speed_data.mean(),
        color="red",
        linestyle="--",
        label=f"Mean: {speed_data.mean():.1f}",
    )
    ax4.axvline(
        speed_data.median(),
        color="orange",
        linestyle="--",
        label=f"Median: {speed_data.median():.1f}",
    )
    ax4.set_xlabel("Average Speed (km/h)")
    ax4.set_ylabel("Count")
    ax4.set_title("Road Average Speed Distribution", fontsize=12, fontweight="bold")
    ax4.legend()

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_overview_plots.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/eda_overview_plots.png")
    plt.close()

    # Geographic scatter plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # School POI locations
    ax1 = axes[0, 0]
    scatter1 = ax1.scatter(
        school_poi["longitude"],
        school_poi["latitude"],
        c=range(len(school_poi)),
        cmap="viridis",
        alpha=0.5,
        s=10,
    )
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title(
        f"School POI Locations (n={len(school_poi):,})", fontsize=12, fontweight="bold"
    )

    # SchoolZone Speed Limit locations
    ax2 = axes[0, 1]
    ax2.scatter(
        schoolzone_speed["pole_longitude"],
        schoolzone_speed["pole_latitude"],
        c=schoolzone_speed["ndetections"],
        cmap="YlOrRd",
        alpha=0.7,
        s=30,
        norm=plt.matplotlib.colors.LogNorm(),
    )
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    ax2.set_title(
        f"SchoolZone Speed Limit Signs (n={len(schoolzone_speed):,})",
        fontsize=12,
        fontweight="bold",
    )
    plt.colorbar(ax2.collections[0], ax2, label="Detections")

    # Remaining Speed Limit locations
    ax3 = axes[1, 0]
    sample = remaining_speed.sample(min(5000, len(remaining_speed)))
    ax3.scatter(
        sample["longitude"],
        sample["latitude"],
        c=sample["ndetections"],
        cmap="plasma",
        alpha=0.5,
        s=10,
        norm=plt.matplotlib.colors.LogNorm(),
    )
    ax3.set_xlabel("Longitude")
    ax3.set_ylabel("Latitude")
    ax3.set_title(
        f"Remaining Speed Limit Signs (n={len(remaining_speed):,}, sampled)",
        fontsize=12,
        fontweight="bold",
    )
    plt.colorbar(ax3.collections[0], ax3, label="Detections")

    # Road network (sample)
    ax4 = axes[1, 1]
    road_sample = road_geometry.sample(min(500, len(road_geometry)))
    for _, row in road_sample.iterrows():
        pts = parse_linestring(row["link_geometry"])[0]
        if pts and len(pts) > 1:
            lons = [p[0] for p in pts]
            lats = [p[1] for p in pts]
            ax4.plot(lons, lats, linewidth=0.5, alpha=0.6)
    ax4.set_xlabel("Longitude")
    ax4.set_ylabel("Latitude")
    ax4.set_title(f"Road Network (sampled)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_geographic_plots.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/eda_geographic_plots.png")
    plt.close()

    # Temporal analysis
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # SchoolZone temporal
    ax1 = axes[0]
    schoolzone_speed["weekof"] = pd.to_datetime(schoolzone_speed["weekof"])
    weekly = schoolzone_speed.groupby(
        schoolzone_speed["weekof"].dt.to_period("W")
    ).size()
    weekly.index = weekly.index.to_timestamp()
    ax1.plot(weekly.index, weekly.values, marker="o", linewidth=2, markersize=4)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Number of Detections")
    ax1.set_title(
        "SchoolZone Speed Limit Detections Over Time", fontsize=12, fontweight="bold"
    )
    ax1.tick_params(axis="x", rotation=45)

    # Speed limit by date
    ax2 = axes[1]
    for speed in schoolzone_speed["speed_limit"].dropna().unique():
        subset = schoolzone_speed[schoolzone_speed["speed_limit"] == speed]
        weekly_s = subset.groupby(subset["weekof"].dt.to_period("W")).size()
        weekly_s.index = weekly_s.index.to_timestamp()
        ax2.plot(
            weekly_s.index,
            weekly_s.values,
            marker="o",
            linewidth=2,
            markersize=4,
            label=f"V{int(speed)}",
        )
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Number of Detections")
    ax2.set_title(
        "SchoolZone Speed Limits Over Time by Speed", fontsize=12, fontweight="bold"
    )
    ax2.legend()
    ax2.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_temporal_plots.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/eda_temporal_plots.png")
    plt.close()

    # Distribution comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Detection count distributions
    ax1 = axes[0, 0]
    ax1.hist(
        np.log10(schoolzone_speed["ndetections"] + 1),
        bins=30,
        alpha=0.7,
        label="SchoolZone",
        color="#e74c3c",
    )
    ax1.hist(
        np.log10(remaining_speed["ndetections"] + 1),
        bins=30,
        alpha=0.7,
        label="Remaining",
        color="#3498db",
    )
    ax1.set_xlabel("log10(Detections + 1)")
    ax1.set_ylabel("Count")
    ax1.set_title("Detection Count Distribution", fontsize=12, fontweight="bold")
    ax1.legend()

    # Supplemental signs pie
    ax2 = axes[0, 1]
    supp = (
        remaining_speed["supplemental_gfrgroup"].fillna("None").value_counts().head(8)
    )
    ax2.pie(
        supp.values,
        labels=supp.index,
        autopct="%1.1f%%",
        colors=plt.cm.Set3(range(len(supp))),
    )
    ax2.set_title("Remaining: Supplemental Sign Types", fontsize=12, fontweight="bold")

    # Road length distribution
    ax3 = axes[1, 0]
    road_geometry["parsed"] = road_geometry["link_geometry"].apply(parse_linestring)
    road_geometry["length"] = road_geometry["parsed"].apply(lambda x: x[1])
    ax3.hist(
        road_geometry["length"], bins=50, color="#27ae60", edgecolor="black", alpha=0.7
    )
    ax3.set_xlabel("Segment Length (degrees)")
    ax3.set_ylabel("Count")
    ax3.set_title("Road Segment Length Distribution", fontsize=12, fontweight="bold")
    ax3.set_xlim(0, 0.1)

    # Travel direction
    ax4 = axes[1, 1]
    dir_dist = road_geometry["travel_direction"].value_counts()
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    ax4.bar(dir_dist.index, dir_dist.values, color=colors[: len(dir_dist)])
    ax4.set_ylabel("Count")
    ax4.set_title("Road Travel Direction Distribution", fontsize=12, fontweight="bold")
    for i, v in enumerate(dir_dist.values):
        ax4.text(i, v + 100, f"{v:,}", ha="center")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_distributions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/eda_distributions.png")
    plt.close()

    print("\nAll visualizations complete!")


def cross_dataset_analysis(school_poi, schoolzone_speed):
    """Analyze relationships between datasets"""
    print("\n" + "=" * 60)
    print("CROSS-DATASET ANALYSIS")
    print("=" * 60)

    # Get school zone sign centroids
    schoolzone_centroid = (
        schoolzone_speed["pole_longitude"].mean(),
        schoolzone_speed["pole_latitude"].mean(),
    )
    print(f"\nSchoolZone Speed Signs Centroid: {schoolzone_centroid}")

    # Get school POI centroid
    school_centroid = (school_poi["longitude"].mean(), school_poi["latitude"].mean())
    print(f"School POI Centroid: {school_centroid}")

    # Distance between centroids
    dist = np.sqrt(
        (schoolzone_centroid[0] - school_centroid[0]) ** 2
        + (schoolzone_centroid[1] - school_centroid[1]) ** 2
    )
    print(f"Distance between centroids: {dist:.4f} degrees")

    # Geographic coverage overlap
    school_lon_range = (school_poi["longitude"].min(), school_poi["longitude"].max())
    school_lat_range = (school_poi["latitude"].min(), school_poi["latitude"].max())
    sz_lon_range = (
        schoolzone_speed["pole_longitude"].min(),
        schoolzone_speed["pole_longitude"].max(),
    )
    sz_lat_range = (
        schoolzone_speed["pole_latitude"].min(),
        schoolzone_speed["pole_latitude"].max(),
    )

    print(f"\nSchool POI geographic bounds:")
    print(f"  Lon: {school_lon_range[0]:.4f} to {school_lon_range[1]:.4f}")
    print(f"  Lat: {school_lat_range[0]:.4f} to {school_lat_range[1]:.4f}")

    print(f"\nSchoolZone Speed Sign geographic bounds:")
    print(f"  Lon: {sz_lon_range[0]:.4f} to {sz_lon_range[1]:.4f}")
    print(f"  Lat: {sz_lat_range[0]:.4f} to {sz_lat_range[1]:.4f}")


def main():
    """Main function to run all EDA"""
    print("=" * 60)
    print("BERLIN HACKATHON DATA - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Load data
    school_poi, schoolzone_speed, remaining_speed, road_geometry = load_all_data()

    # Individual analysis
    analyze_school_poi(school_poi)
    analyze_schoolzone_speed(schoolzone_speed)
    analyze_remaining_speed(remaining_speed)
    analyze_road_geometry(road_geometry)
    analyze_mapillary_images()
    cross_dataset_analysis(school_poi, schoolzone_speed)

    # Create visualizations
    create_visualizations(school_poi, schoolzone_speed, remaining_speed, road_geometry)

    print("\n" + "=" * 60)
    print("EDA COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
