
import csv
import numpy as np
from pathlib import Path

# ============================================================
# EXPERIMENT 18
# CIFAR-10-C ROBUSTNESS STATISTICAL ANALYSIS
# ============================================================

RESULTS_FILE = Path(
    "results/cifar10c_robustness_results.csv"
)

SUMMARY_FILE = Path(
    "results/cifar10c_robustness_summary.csv"
)

OUTPUT_DIR = Path(
    "results/robustness_statistical_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 70)
print("CIFAR-10-C ROBUSTNESS STATISTICAL ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD RESULTS
# ------------------------------------------------------------

if not RESULTS_FILE.exists():
    raise FileNotFoundError(RESULTS_FILE)

records = []

with open(
    RESULTS_FILE,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        records.append({
            "corruption": row["corruption"],
            "severity": int(row["severity"]),
            "accuracy": float(row["accuracy"])
        })

print("Total observations:", len(records))

if len(records) != 95:
    raise ValueError(
        f"Expected 95 observations, found {len(records)}"
    )

# ------------------------------------------------------------
# 2. LOAD CLEAN AND OVERALL SUMMARY
# ------------------------------------------------------------

with open(
    SUMMARY_FILE,
    "r",
    encoding="utf-8"
) as file:

    summary = next(csv.DictReader(file))

clean_accuracy = float(
    summary["clean_accuracy"]
)

mean_corruption_accuracy = float(
    summary["mean_corruption_accuracy"]
)

accuracy_drop = float(
    summary["accuracy_drop_percentage_points"]
)

print("\nOVERALL ROBUSTNESS")

print("Clean accuracy:", round(clean_accuracy, 4))

print(
    "Mean corruption accuracy:",
    round(mean_corruption_accuracy, 4)
)

print(
    "Accuracy drop:",
    round(accuracy_drop, 4),
    "percentage points"
)

# ------------------------------------------------------------
# 3. GROUP RESULTS BY CORRUPTION
# ------------------------------------------------------------

corruptions = sorted(
    set(row["corruption"] for row in records)
)

severity_results = {}
corruption_results = []

for corruption in corruptions:

    selected = [
        row for row in records
        if row["corruption"] == corruption
    ]

    selected.sort(
        key=lambda x: x["severity"]
    )

    accuracies = np.array(
        [row["accuracy"] for row in selected],
        dtype=np.float64
    )

    severities = np.array(
        [row["severity"] for row in selected],
        dtype=np.float64
    )

    if len(accuracies) != 5:
        raise ValueError(
            f"{corruption} does not contain 5 severity levels"
        )

    severity_results[corruption] = accuracies

    correlation = np.corrcoef(
        severities,
        accuracies
    )[0, 1]

    mean_accuracy = np.mean(accuracies)

    minimum_accuracy = np.min(accuracies)

    maximum_accuracy = np.max(accuracies)

    degradation = (
        accuracies[0] - accuracies[-1]
    )

    corruption_results.append({

        "corruption": corruption,

        "severity_1_accuracy": accuracies[0],

        "severity_2_accuracy": accuracies[1],

        "severity_3_accuracy": accuracies[2],

        "severity_4_accuracy": accuracies[3],

        "severity_5_accuracy": accuracies[4],

        "mean_accuracy": mean_accuracy,

        "minimum_accuracy": minimum_accuracy,

        "maximum_accuracy": maximum_accuracy,

        "severity_accuracy_correlation": correlation,

        "severity_1_to_5_drop": degradation

    })

# ------------------------------------------------------------
# 4. SORT CORRUPTION PERFORMANCE
# ------------------------------------------------------------

corruption_results.sort(
    key=lambda x: x["mean_accuracy"],
    reverse=True
)

print("\n" + "=" * 70)
print("CORRUPTION PERFORMANCE RANKING")
print("=" * 70)

for index, result in enumerate(
    corruption_results,
    start=1
):

    print(
        f"{index:02d}. "
        f"{result['corruption']:22s} "
        f"Mean accuracy: "
        f"{result['mean_accuracy']:.2f}%"
    )

# ------------------------------------------------------------
# 5. SEVERITY-LEVEL ANALYSIS
# ------------------------------------------------------------

severity_summary = []

print("\n" + "=" * 70)
print("SEVERITY-LEVEL ANALYSIS")
print("=" * 70)

for severity in range(1, 6):

    values = np.array([
        row["accuracy"]
        for row in records
        if row["severity"] == severity
    ])

    mean_accuracy = np.mean(values)

    standard_deviation = np.std(
        values,
        ddof=1
    )

    severity_summary.append({

        "severity": severity,

        "mean_accuracy": mean_accuracy,

        "standard_deviation_across_corruptions": standard_deviation,

        "number_of_corruptions": len(values)

    })

    print(
        f"Severity {severity}: "
        f"Mean accuracy = {mean_accuracy:.2f}% "
        f"| SD = {standard_deviation:.2f}"
    )

# ------------------------------------------------------------
# 6. CORRELATION ANALYSIS
# ------------------------------------------------------------

all_severities = np.array([
    row["severity"]
    for row in records
], dtype=np.float64)

all_accuracies = np.array([
    row["accuracy"]
    for row in records
], dtype=np.float64)

overall_correlation = np.corrcoef(
    all_severities,
    all_accuracies
)[0, 1]

print("\nOverall severity-accuracy correlation:")

print(round(overall_correlation, 5))

# ------------------------------------------------------------
# 7. CORRUPTION CATEGORY GROUPS
# ------------------------------------------------------------

categories = {

    "Noise": [
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
        "speckle_noise"
    ],

    "Blur": [
        "defocus_blur",
        "glass_blur",
        "motion_blur",
        "zoom_blur",
        "gaussian_blur"
    ],

    "Weather": [
        "snow",
        "frost",
        "fog",
        "brightness",
        "spatter"
    ],

    "Digital": [
        "contrast",
        "elastic_transform",
        "jpeg_compression",
        "pixelate",
        "saturate"
    ]

}

category_results = []

print("\n" + "=" * 70)
print("CORRUPTION CATEGORY ANALYSIS")
print("=" * 70)

for category, members in categories.items():

    values = []

    for corruption in members:

        if corruption not in severity_results:
            raise ValueError(
                f"Missing corruption: {corruption}"
            )

        values.extend(
            severity_results[corruption].tolist()
        )

    mean_accuracy = np.mean(values)

    category_results.append({

        "category": category,

        "number_of_conditions": len(values),

        "mean_accuracy": mean_accuracy

    })

    print(
        category,
        ":",
        round(mean_accuracy, 2),
        "%"
    )

# ------------------------------------------------------------
# 8. SAVE CORRUPTION RESULTS
# ------------------------------------------------------------

corruption_output = (
    OUTPUT_DIR / "corruption_analysis.csv"
)

with open(
    corruption_output,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=corruption_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(corruption_results)

# ------------------------------------------------------------
# 9. SAVE SEVERITY RESULTS
# ------------------------------------------------------------

severity_output = (
    OUTPUT_DIR / "severity_analysis.csv"
)

with open(
    severity_output,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=severity_summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(severity_summary)

# ------------------------------------------------------------
# 10. SAVE CATEGORY RESULTS
# ------------------------------------------------------------

category_output = (
    OUTPUT_DIR / "category_analysis.csv"
)

with open(
    category_output,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=category_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(category_results)

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

best = corruption_results[0]

worst = corruption_results[-1]

print("\n" + "=" * 70)
print("FINAL ROBUSTNESS ANALYSIS")
print("=" * 70)

print("Clean accuracy:", round(clean_accuracy, 2), "%")

print(
    "Mean corruption accuracy:",
    round(mean_corruption_accuracy, 2),
    "%"
)

print(
    "Accuracy drop:",
    round(accuracy_drop, 2),
    "percentage points"
)

print(
    "Best corruption:",
    best["corruption"],
    round(best["mean_accuracy"], 2),
    "%"
)

print(
    "Worst corruption:",
    worst["corruption"],
    round(worst["mean_accuracy"], 2),
    "%"
)

print(
    "Severity correlation:",
    round(overall_correlation, 5)
)

print("\nSaved files:")

print(corruption_output)

print(severity_output)

print(category_output)

print("\nROBUSTNESS STATISTICAL ANALYSIS COMPLETED")

print("=" * 70)
