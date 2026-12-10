
"""
EXPERIMENT 22
COMPARATIVE ROBUSTNESS ANALYSIS

Compares:
1. SimCLR self-supervised ResNet-18
2. Supervised ResNet-18

Uses existing CIFAR-10-C results.
No training or dataset download is required.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

SIMCLR_RESULTS = (
    "results/cifar10c_robustness_results.csv"
)

SUPERVISED_RESULTS = (
    "results/supervised_baseline/robustness/"
    "supervised_cifar10c_robustness_results.csv"
)

OUTPUT_DIR = (
    "results/comparative_robustness_analysis"
)

# Clean accuracies from the completed experiments
SIMCLR_CLEAN_ACCURACY = 71.90
SUPERVISED_CLEAN_ACCURACY = 93.76

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 22: COMPARATIVE ROBUSTNESS ANALYSIS")
print("=" * 70)


# ============================================================
# 2. VERIFY INPUT FILES
# ============================================================

for path in [SIMCLR_RESULTS, SUPERVISED_RESULTS]:

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required result file not found:\n{path}"
        )

print("\nBoth input CSV files found.")


# ============================================================
# 3. LOAD RESULTS
# ============================================================

print("\nLoading SimCLR results...")

simclr = pd.read_csv(SIMCLR_RESULTS)

print("Loading supervised results...")

supervised = pd.read_csv(SUPERVISED_RESULTS)


# ============================================================
# 4. VALIDATE DATA
# ============================================================

required_columns = {
    "corruption",
    "severity",
    "accuracy"
}

for name, dataframe in [
    ("SimCLR", simclr),
    ("Supervised", supervised)
]:

    missing = required_columns - set(
        dataframe.columns
    )

    if missing:
        raise ValueError(
            f"{name} results missing columns: {missing}"
        )

    dataframe["severity"] = pd.to_numeric(
        dataframe["severity"],
        errors="raise"
    )

    dataframe["accuracy"] = pd.to_numeric(
        dataframe["accuracy"],
        errors="raise"
    )

    if dataframe.duplicated(
        ["corruption", "severity"]
    ).any():

        raise ValueError(
            f"Duplicate corruption/severity rows in {name}."
        )

    if not dataframe["accuracy"].between(
        0, 100
    ).all():

        raise ValueError(
            f"Unexpected accuracy values in {name}."
        )


# ============================================================
# 5. MERGE SIMCLR AND SUPERVISED RESULTS
# ============================================================

print("\nMerging experiment results...")

comparison = pd.merge(
    simclr[
        ["corruption", "severity", "accuracy"]
    ],
    supervised[
        ["corruption", "severity", "accuracy"]
    ],
    on=["corruption", "severity"],
    how="outer",
    suffixes=("_simclr", "_supervised"),
    indicator=True
)

if not (comparison["_merge"] == "both").all():

    raise ValueError(
        "The two experiments do not contain matching "
        "corruption/severity conditions."
    )

comparison = comparison.drop(
    columns=["_merge"]
)

comparison = comparison.sort_values(
    ["corruption", "severity"]
).reset_index(drop=True)

if len(comparison) != 95:
    raise ValueError(
        f"Expected 95 conditions, found {len(comparison)}."
    )

comparison["accuracy_difference"] = (
    comparison["accuracy_supervised"]
    - comparison["accuracy_simclr"]
)

comparison["better_absolute_accuracy"] = np.where(
    comparison["accuracy_difference"] > 0,
    "Supervised",
    np.where(
        comparison["accuracy_difference"] < 0,
        "SimCLR",
        "Equal"
    )
)

print("Comparison completed.")
print(f"Matched conditions: {len(comparison)}")


# ============================================================
# 6. OVERALL COMPARISON
# ============================================================

simclr_mean = comparison[
    "accuracy_simclr"
].mean()

supervised_mean = comparison[
    "accuracy_supervised"
].mean()

simclr_drop = (
    SIMCLR_CLEAN_ACCURACY - simclr_mean
)

supervised_drop = (
    SUPERVISED_CLEAN_ACCURACY - supervised_mean
)

simclr_retention = (
    simclr_mean / SIMCLR_CLEAN_ACCURACY
) * 100

supervised_retention = (
    supervised_mean / SUPERVISED_CLEAN_ACCURACY
) * 100

simclr_wins = int(
    (comparison["accuracy_difference"] < 0).sum()
)

supervised_wins = int(
    (comparison["accuracy_difference"] > 0).sum()
)

ties = int(
    (comparison["accuracy_difference"] == 0).sum()
)

overall = pd.DataFrame([
    {
        "model": "SimCLR",
        "clean_accuracy": SIMCLR_CLEAN_ACCURACY,
        "mean_corruption_accuracy": simclr_mean,
        "accuracy_drop": simclr_drop,
        "accuracy_retention_percent": simclr_retention
    },
    {
        "model": "Supervised",
        "clean_accuracy": SUPERVISED_CLEAN_ACCURACY,
        "mean_corruption_accuracy": supervised_mean,
        "accuracy_drop": supervised_drop,
        "accuracy_retention_percent": supervised_retention
    }
])

overall_path = os.path.join(
    OUTPUT_DIR,
    "overall_model_comparison.csv"
)

overall.to_csv(
    overall_path,
    index=False
)


# ============================================================
# 7. CORRUPTION-WISE COMPARISON
# ============================================================

corruption_summary = (
    comparison.groupby("corruption")
    .agg(
        simclr_mean_accuracy=(
            "accuracy_simclr", "mean"
        ),
        supervised_mean_accuracy=(
            "accuracy_supervised", "mean"
        ),
        mean_accuracy_difference=(
            "accuracy_difference", "mean"
        ),
        simclr_std=(
            "accuracy_simclr", "std"
        ),
        supervised_std=(
            "accuracy_supervised", "std"
        )
    )
    .reset_index()
)

corruption_summary["better_model"] = np.where(
    corruption_summary["mean_accuracy_difference"] > 0,
    "Supervised",
    np.where(
        corruption_summary["mean_accuracy_difference"] < 0,
        "SimCLR",
        "Equal"
    )
)

corruption_summary = corruption_summary.sort_values(
    "mean_accuracy_difference",
    ascending=False
)

corruption_path = os.path.join(
    OUTPUT_DIR,
    "corruption_wise_comparison.csv"
)

corruption_summary.to_csv(
    corruption_path,
    index=False
)


# ============================================================
# 8. SEVERITY-WISE COMPARISON
# ============================================================

severity_summary = (
    comparison.groupby("severity")
    .agg(
        simclr_mean_accuracy=(
            "accuracy_simclr", "mean"
        ),
        supervised_mean_accuracy=(
            "accuracy_supervised", "mean"
        ),
        mean_accuracy_difference=(
            "accuracy_difference", "mean"
        ),
        simclr_std=(
            "accuracy_simclr", "std"
        ),
        supervised_std=(
            "accuracy_supervised", "std"
        )
    )
    .reset_index()
)

severity_path = os.path.join(
    OUTPUT_DIR,
    "severity_wise_comparison.csv"
)

severity_summary.to_csv(
    severity_path,
    index=False
)


# ============================================================
# 9. SAVE ALL 95 CONDITION COMPARISONS
# ============================================================

condition_path = os.path.join(
    OUTPUT_DIR,
    "all_95_condition_comparison.csv"
)

comparison.to_csv(
    condition_path,
    index=False
)


# ============================================================
# 10. GRAPH 1: OVERALL CORRUPTION ACCURACY
# ============================================================

plt.figure(figsize=(9, 6))

models = ["SimCLR", "Supervised"]

accuracies = [
    simclr_mean,
    supervised_mean
]

bars = plt.bar(
    models,
    accuracies
)

plt.ylabel("Mean Corruption Accuracy (%)")
plt.title("SimCLR vs Supervised: Mean Corruption Accuracy")
plt.ylim(0, 100)

for bar, value in zip(bars, accuracies):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_overall_robustness_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 11. GRAPH 2: SEVERITY-WISE ACCURACY
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    severity_summary["severity"],
    severity_summary["simclr_mean_accuracy"],
    marker="o",
    label="SimCLR"
)

plt.plot(
    severity_summary["severity"],
    severity_summary["supervised_mean_accuracy"],
    marker="s",
    label="Supervised"
)

plt.xlabel("Corruption Severity")
plt.ylabel("Mean Accuracy (%)")
plt.title("Accuracy Across Corruption Severity Levels")

plt.xticks([1, 2, 3, 4, 5])
plt.ylim(0, 100)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "02_severity_wise_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 12. GRAPH 3: CORRUPTION-WISE ACCURACY
# ============================================================

plot_data = corruption_summary.sort_values(
    "simclr_mean_accuracy",
    ascending=True
)

positions = np.arange(
    len(plot_data)
)

width = 0.38

plt.figure(figsize=(14, 9))

plt.barh(
    positions - width / 2,
    plot_data["simclr_mean_accuracy"],
    height=width,
    label="SimCLR"
)

plt.barh(
    positions + width / 2,
    plot_data["supervised_mean_accuracy"],
    height=width,
    label="Supervised"
)

plt.yticks(
    positions,
    plot_data["corruption"]
)

plt.xlabel("Mean Accuracy (%)")
plt.ylabel("Corruption Type")

plt.title(
    "SimCLR vs Supervised Across 19 Corruption Types"
)

plt.xlim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "03_corruption_wise_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 13. GRAPH 4: MODEL ACCURACY SCATTER PLOT
# ============================================================

plt.figure(figsize=(8, 8))

plt.scatter(
    comparison["accuracy_simclr"],
    comparison["accuracy_supervised"],
    alpha=0.7
)

plt.plot(
    [0, 100],
    [0, 100],
    linestyle="--"
)

plt.xlabel("SimCLR Accuracy (%)")
plt.ylabel("Supervised Accuracy (%)")

plt.title(
    "Accuracy Comparison Across 95 Conditions"
)

plt.xlim(0, 100)
plt.ylim(0, 100)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "04_condition_accuracy_scatter.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 22 COMPLETED")
print("=" * 70)

print("\nOVERALL RESULTS")

print(
    f"SimCLR clean accuracy: "
    f"{SIMCLR_CLEAN_ACCURACY:.2f}%"
)

print(
    f"Supervised clean accuracy: "
    f"{SUPERVISED_CLEAN_ACCURACY:.2f}%"
)

print(
    f"SimCLR mean corruption accuracy: "
    f"{simclr_mean:.2f}%"
)

print(
    f"Supervised mean corruption accuracy: "
    f"{supervised_mean:.2f}%"
)

print(
    f"SimCLR clean-to-corruption drop: "
    f"{simclr_drop:.2f} percentage points"
)

print(
    f"Supervised clean-to-corruption drop: "
    f"{supervised_drop:.2f} percentage points"
)

print(
    f"SimCLR accuracy retention: "
    f"{simclr_retention:.2f}%"
)

print(
    f"Supervised accuracy retention: "
    f"{supervised_retention:.2f}%"
)

print("\nABSOLUTE ACCURACY WINS ACROSS 95 CONDITIONS")

print(f"SimCLR wins: {simclr_wins}")
print(f"Supervised wins: {supervised_wins}")
print(f"Ties: {ties}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nGENERATED FILES:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)

print("\nIMPORTANT RESEARCH NOTES:")
print(
    "1. These are descriptive comparisons of the "
    "existing experiment results."
)

print(
    "2. Accuracy retention is the ratio of mean "
    "corruption accuracy to clean accuracy."
)

print(
    "3. No statistical significance or causal claim "
    "is established by this experiment."
)

print(
    "4. The two models have different clean accuracies "
    "and training procedures."
)

print(
    "5. These results are not official CIFAR-10-C mCE."
)

print("=" * 70)
