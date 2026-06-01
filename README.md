# Spatial Building Pattern Mining

This repository contains a spatial data mining project that analyzes collocation and anti-collocation patterns among different building types in the Zinj KML dataset.

The project converts building polygons from a KML file into a point-of-interest dataset and uses k-nearest-neighbor distance curves to compare observed spatial patterns against randomized baseline datasets.

---

## Project Overview

The goal of this project is to study whether certain building types tend to appear near or far from each other in geographic space.

The analysis focuses on six building types:

* `single_house`
* `garage`
* `commercial_building`
* `light_building`
* `collective_house`
* `school`

The main questions are:

1. Are `commercial_building` objects collocated with other `commercial_building` objects?
2. How is `collective_house` spatially related to the other required building types?

To answer these questions, the project computes k-nearest-neighbor distance curves for selected building-type pairs and compares the observed curves with randomized baselines.

---

## Methodology

### 1. KML Data Extraction

The input dataset is:

```text
Zinj.kml
```

The script extracts:

* longitude
* latitude
* building type

For each building polygon, the first coordinate point is used as the representative building location.

The extracted dataset is represented as:

```text
Z = (longitude, latitude, building_type)
```

---

### 2. Building Type Filtering

Only the six required building types are kept:

```text
single_house
garage
commercial_building
light_building
collective_house
school
```

---

### 3. Local Coordinate Conversion

Longitude and latitude are converted into approximate local x/y coordinates in meters. This allows distance calculations to be performed in a more interpretable unit.

Because the dataset covers only a local area, this approximate conversion is sufficient for this analysis.

---

### 4. Randomized Baselines

The project creates three randomized versions of the dataset:

```text
Z'1, Z'2, Z'3
```

In each randomized dataset:

* building locations are kept fixed
* building type labels are randomly swapped
* class frequencies are preserved
* each randomized dataset uses 5,000 label swaps

This removes most original spatial association structure while keeping the same class distribution.

---

### 5. k-Nearest-Neighbor Distance Curves

For each ordered pair of building types `(G, R)`, the script computes the average distance from each object in group `G` to its k-th nearest object in group `R`.

The interpretation is:

| Observed Curve Pattern                      | Interpretation                           |
| ------------------------------------------- | ---------------------------------------- |
| Observed curve below randomized baseline    | Collocation                              |
| Observed curve above randomized baseline    | Anti-collocation                         |
| Observed curve close to randomized baseline | Close to random / no strong relationship |

For same-type analysis, such as `commercial_building` vs. `commercial_building`, the code removes the self-match when computing nearest neighbors.

---

## Main Results

| Pattern                                         | Conclusion      |
| ----------------------------------------------- | --------------- |
| `commercial_building` vs. `commercial_building` | Collocated      |
| `collective_house` vs. `single_house`           | Anti-collocated |
| `collective_house` vs. `garage`                 | Close to random |
| `collective_house` vs. `commercial_building`    | Anti-collocated |
| `collective_house` vs. `light_building`         | Anti-collocated |
| `collective_house` vs. `school`                 | Anti-collocated |

Overall, the results suggest that the Zinj dataset contains non-random spatial structure. Commercial buildings tend to cluster near other commercial buildings, while collective houses tend to be spatially separated from most other studied building types.

---

## Repository Structure

```text
spatial-building-pattern-mining/
│
├── README.md
├── Task3-Weixuan-Chen.py
├── Zinj.kml
└── task3_output/
    ├── extracted datasets
    ├── randomized datasets
    ├── kNN curve CSV files
    ├── plot PNG files
    └── summary CSV
```

---

## How to Run

Put the Python script and KML file in the same folder:

```text
Task3-Weixuan-Chen.py
Zinj.kml
```

Then run:

```bash
python Task3-Weixuan-Chen.py
```

The script will create an output folder:

```text
task3_output/
```

---

## Required Packages

Install the required Python packages:

```bash
pip install numpy pandas matplotlib scipy
```

---

## Output Files

The script generates:

* extracted point-of-interest datasets
* randomized baseline datasets
* k-nearest-neighbor distance curve CSV files
* kNN curve plots
* a summary CSV file with automatic pattern labels

---

## Tools Used

* Python
* NumPy
* pandas
* matplotlib
* SciPy `cKDTree`
* KML geographic data

---

## Notes

This project uses an approximate local meter conversion for longitude and latitude. This is acceptable for this analysis because the dataset covers a limited geographic area.

The automatic labels in the summary CSV provide a quick interpretation of each pattern, but the final conclusions should be based on both the numeric summary and visual inspection of the kNN distance curves.

