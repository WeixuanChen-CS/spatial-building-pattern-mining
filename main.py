import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree


# -----------------------------
# Settings
# -----------------------------
KML_FILE = "Zinj.kml"
OUT_DIR = "task3_output"
N_RANDOM_DATASETS = 3
N_SWAPS = 5000
RANDOM_SEED = 6335

# Only keep the 6 classes mentioned in the assignment
TARGET_TYPES = [
    "single_house",
    "garage",
    "commercial_building",
    "light_building",
    "collective_house",
    "school",
]

# Required analyses from the handout
PATTERNS_TO_STUDY = [
    ("commercial_building", "commercial_building"),
    ("collective_house", "single_house"),
    ("collective_house", "garage"),
    ("collective_house", "commercial_building"),
    ("collective_house", "light_building"),
    ("collective_house", "school"),
]


# -----------------------------
# Step 1: Read KML and create Z
# -----------------------------
def get_building_type(placemark, ns):
    """Try to read the building type from description first, then ExtendedData."""
    # Old part of the file
    desc = placemark.find("kml:description", ns)
    if desc is not None and desc.text:
        m = re.search(r"nature:</b>\s*<i>([^<]+)</i>", desc.text)
        if m:
            return m.group(1).strip()

    # Newer / alternative part of the file
    for item in placemark.findall(".//kml:SimpleData", ns):
        if item.attrib.get("name") == "nature" and item.text:
            return item.text.strip()

    return None



def get_first_point(placemark, ns):
    """Extract the first longitude/latitude pair from the polygon."""
    coords = placemark.find(".//kml:coordinates", ns)
    if coords is None or not coords.text:
        return None, None

    text = coords.text.strip()
    if not text:
        return None, None

    first_token = text.split()[0]
    parts = first_token.split(",")
    if len(parts) < 2:
        return None, None

    lon = float(parts[0])
    lat = float(parts[1])
    return lon, lat



def load_zinj_as_dataframe(kml_path):
    ns = {"kml": "http://earth.google.com/kml/2.0"}
    tree = ET.parse(kml_path)
    root = tree.getroot()

    rows = []
    for placemark in root.findall(".//kml:Placemark", ns):
        btype = get_building_type(placemark, ns)
        lon, lat = get_first_point(placemark, ns)

        if btype is None or lon is None or lat is None:
            continue

        rows.append([lon, lat, btype])

    df = pd.DataFrame(rows, columns=["longitude", "latitude", "building_type"])
    return df


# -----------------------------
# Step 2: Small coordinate conversion
# -----------------------------
def add_xy_in_meters(df):
    """
    Convert lon/lat to approximate local x/y in meters.
    This is enough here because the dataset only covers a few neighborhoods.
    """
    df = df.copy()
    lat0 = df["latitude"].mean()
    lon0 = df["longitude"].mean()

    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))

    df["x"] = (df["longitude"] - lon0) * meters_per_deg_lon
    df["y"] = (df["latitude"] - lat0) * meters_per_deg_lat
    return df


# -----------------------------
# Step 3: Randomized datasets Z'
# -----------------------------
def swap_labels(labels, n_swaps=5000, rng=None):
    """Randomize labels by repeatedly swapping two class labels."""
    if rng is None:
        rng = np.random.default_rng(0)

    labels = np.array(labels, dtype=object).copy()
    n = len(labels)

    for _ in range(n_swaps):
        i, j = rng.integers(0, n, size=2)
        labels[i], labels[j] = labels[j], labels[i]

    return labels



def make_random_versions(df, n_versions=3, n_swaps=5000, seed=6335):
    versions = []
    for i in range(n_versions):
        rng = np.random.default_rng(seed + i)
        temp = df.copy()
        temp["building_type"] = swap_labels(temp["building_type"].values, n_swaps=n_swaps, rng=rng)
        versions.append(temp)
    return versions


# -----------------------------
# Step 4: k values from the slide
# -----------------------------
def build_k_values(n_red):
    """
    Use k = ceil(0.1% * n_red), then multiply by 1.5 each time,
    until k reaches at most 50% of the red objects.
    For small classes this naturally starts at 1.
    """
    max_allowed = max(1, math.floor(0.5 * n_red))
    start_k = max(1, math.ceil(0.001 * n_red))

    k_values = []
    current = start_k
    while current <= max_allowed:
        if current not in k_values:
            k_values.append(current)
        next_k = math.ceil(current * 1.5)
        if next_k == current:
            next_k += 1
        current = next_k

    if k_values[-1] != max_allowed:
        k_values.append(max_allowed)

    return k_values


# -----------------------------
# Step 5: kNN distance curve
# -----------------------------
def compute_knn_curve(df, green_type, red_type):
    green = df[df["building_type"] == green_type][["x", "y"]].to_numpy()
    red = df[df["building_type"] == red_type][["x", "y"]].to_numpy()

    if len(green) == 0 or len(red) == 0:
        raise ValueError(f"No points found for {green_type} or {red_type}.")

    same_type = green_type == red_type
    effective_red_count = len(red) - 1 if same_type else len(red)
    if effective_red_count <= 0:
        raise ValueError(f"Not enough points for same-type analysis: {green_type}")

    k_values = build_k_values(effective_red_count)
    max_k = max(k_values)

    tree = cKDTree(red)

    if same_type:
        # Need one extra neighbor because the nearest point is the point itself.
        dists, _ = tree.query(green, k=max_k + 1)
        if dists.ndim == 1:
            dists = dists.reshape(-1, 1)
        dists = dists[:, 1:]  # remove self-distance
    else:
        dists, _ = tree.query(green, k=max_k)
        if dists.ndim == 1:
            dists = dists.reshape(-1, 1)

    curve_rows = []
    for k in k_values:
        avg_dist = dists[:, k - 1].mean()
        curve_rows.append([k, avg_dist])

    curve = pd.DataFrame(curve_rows, columns=["k", "avg_distance_m"])
    curve["green_type"] = green_type
    curve["red_type"] = red_type
    curve["n_green"] = len(green)
    curve["n_red"] = len(red)
    return curve


# -----------------------------
# Step 6: Compare real vs random
# -----------------------------
def summarize_pattern(real_curve, random_mean_curve):
    """
    A simple summary rule:
    - lower real distances than random => collocation
    - higher real distances than random => anti-collocation
    - close curves => neither / close to random

    I use the first half of k values because near-neighbor behavior is the most informative here.
    """
    merged = real_curve.merge(
        random_mean_curve[["k", "avg_distance_m"]],
        on="k",
        suffixes=("_real", "_rand"),
    )

    use_n = max(3, len(merged) // 2)
    small_k = merged.iloc[:use_n].copy()
    small_k["pct_diff"] = (small_k["avg_distance_m_real"] - small_k["avg_distance_m_rand"]) / small_k["avg_distance_m_rand"]
    mean_pct_diff = small_k["pct_diff"].mean()

    if mean_pct_diff <= -0.08:
        label = "collocated"
    elif mean_pct_diff >= 0.08:
        label = "anti-collocated"
    else:
        label = "neither / close to random"

    out = {
        "mean_pct_diff_small_k": mean_pct_diff,
        "rough_conclusion": label,
    }
    return out


# -----------------------------
# Step 7: Plot curves
# -----------------------------
def save_curve_plot(real_curve, random_curves, out_path, title):
    plt.figure(figsize=(8, 5))

    plt.plot(real_curve["k"], real_curve["avg_distance_m"], marker="o", linewidth=2, label="Observed Z")

    for i, rc in enumerate(random_curves, start=1):
        plt.plot(rc["k"], rc["avg_distance_m"], linestyle="--", alpha=0.7, label=f"Random Z' {i}")

    random_mean = pd.concat(random_curves).groupby("k", as_index=False)["avg_distance_m"].mean()
    plt.plot(random_mean["k"], random_mean["avg_distance_m"], marker="s", linewidth=2, label="Mean random")

    plt.xlabel("k")
    plt.ylabel("Average distance to k-th nearest neighbor (meters)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Read the KML file and create the raw Z table
    raw_df = load_zinj_as_dataframe(KML_FILE)
    raw_df.to_csv(os.path.join(OUT_DIR, "Z_all_categories.csv"), index=False)

    # Keep only the 6 classes mentioned in the task
    df = raw_df[raw_df["building_type"].isin(TARGET_TYPES)].copy()
    df = add_xy_in_meters(df)
    df.to_csv(os.path.join(OUT_DIR, "Z_task3_six_types.csv"), index=False)

    # Save simple counts for the report
    counts = df["building_type"].value_counts().rename_axis("building_type").reset_index(name="count")
    counts.to_csv(os.path.join(OUT_DIR, "building_type_counts.csv"), index=False)

    # Create randomized datasets and save them too
    random_versions = make_random_versions(df, n_versions=N_RANDOM_DATASETS, n_swaps=N_SWAPS, seed=RANDOM_SEED)
    for i, temp in enumerate(random_versions, start=1):
        temp.to_csv(os.path.join(OUT_DIR, f"Z_random_{i}.csv"), index=False)

    summary_rows = []

    # Analyze the required patterns
    for green_type, red_type in PATTERNS_TO_STUDY:
        safe_name = f"{green_type}__{red_type}"

        real_curve = compute_knn_curve(df, green_type, red_type)
        real_curve.to_csv(os.path.join(OUT_DIR, f"curve_real_{safe_name}.csv"), index=False)

        random_curves = []
        for i, temp in enumerate(random_versions, start=1):
            rc = compute_knn_curve(temp, green_type, red_type)
            rc.to_csv(os.path.join(OUT_DIR, f"curve_random{i}_{safe_name}.csv"), index=False)
            random_curves.append(rc)

        random_mean_curve = pd.concat(random_curves).groupby("k", as_index=False)["avg_distance_m"].mean()
        random_mean_curve.to_csv(os.path.join(OUT_DIR, f"curve_random_mean_{safe_name}.csv"), index=False)

        info = summarize_pattern(real_curve, random_mean_curve)
        summary_rows.append({
            "green_type": green_type,
            "red_type": red_type,
            "mean_pct_diff_small_k": info["mean_pct_diff_small_k"],
            "rough_conclusion": info["rough_conclusion"],
        })

        title = f"kNN curve: {green_type} vs {red_type}"
        plot_path = os.path.join(OUT_DIR, f"plot_{safe_name}.png")
        save_curve_plot(real_curve, random_curves, plot_path, title)

    # Save summary table
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUT_DIR, "task3_summary.csv"), index=False)

    print("Done.")
    print(f"All outputs were saved in: {OUT_DIR}")
    print("\nBuilding counts used in Task 3:")
    print(counts.to_string(index=False))
    print("\nSummary of patterns:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
