
"""
EXPERIMENT 31
Multi-Seed Comparative Statistical Analysis

Compares:
- Experiment 29: Supervised data-efficiency results
- Experiment 30: SimCLR data-efficiency results

Matching:
- Five seeds: 11, 22, 33, 42, 55
- Four fractions: 1%, 10%, 25%, 100%
- 20 paired configurations

Outputs:
results/multi_seed_validation/comparative_statistical_analysis/
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import wilcoxon


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = "results/multi_seed_validation"

SIMCLR_PATH = os.path.join(
    BASE_DIR,
    "simclr_data_efficiency",
    "multiseed_simclr_results.csv"
)

# Correct Experiment 29 path
SUPERVISED_PATH = os.path.join(
    BASE_DIR,
    "supervised_data_efficiency",
    "multiseed_supervised_results.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "comparative_statistical_analysis"
)

PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

EXPECTED_SEEDS = [11, 22, 33, 42, 55]
EXPECTED_IMAGES = [500, 5000, 12500, 50000]

FRACTION_LABELS = {
    500: "1%",
    5000: "10%",
    12500: "25%",
    50000: "100%"
}

ALPHA = 0.05

os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("EXPERIMENT 31: MULTI-SEED COMPARATIVE STATISTICAL ANALYSIS")
print("=" * 75)

for path in [SIMCLR_PATH, SUPERVISED_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nRequired input file not found:\n{path}\n"
            "Check the Experiment 29 and Experiment 30 result folders."
        )

simclr = pd.read_csv(SIMCLR_PATH)
supervised = pd.read_csv(SUPERVISED_PATH)

required_columns = [
    "seed",
    "training_images",
    "test_accuracy",
    "macro_f1"
]

for name, df in [
    ("SimCLR", simclr),
    ("Supervised", supervised)
]:
    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(
            f"{name} CSV is missing required columns: {missing}"
        )

print("\nInput files loaded successfully.")
print("SimCLR rows:", len(simclr))
print("Supervised rows:", len(supervised))


# ============================================================
# 3. VALIDATE AND PREPARE DATA
# ============================================================

simclr = simclr.copy()
supervised = supervised.copy()

for df in [simclr, supervised]:
    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
    df["training_images"] = pd.to_numeric(
        df["training_images"], errors="raise"
    ).astype(int)

    df["test_accuracy"] = pd.to_numeric(
        df["test_accuracy"], errors="raise"
    )

    df["macro_f1"] = pd.to_numeric(
        df["macro_f1"], errors="raise"
    )

    df["fraction"] = df["training_images"].map(FRACTION_LABELS)

    if df["fraction"].isna().any():
        raise ValueError("Unexpected training_images value found.")

if simclr.duplicated(["seed", "training_images"]).any():
    raise ValueError("Duplicate SimCLR seed/fraction configurations.")

if supervised.duplicated(["seed", "training_images"]).any():
    raise ValueError("Duplicate supervised seed/fraction configurations.")

simclr = simclr[
    simclr["seed"].isin(EXPECTED_SEEDS)
    & simclr["training_images"].isin(EXPECTED_IMAGES)
].copy()

supervised = supervised[
    supervised["seed"].isin(EXPECTED_SEEDS)
    & supervised["training_images"].isin(EXPECTED_IMAGES)
].copy()

print("\nValidated configurations:")
print("Expected seeds:", EXPECTED_SEEDS)
print("Expected image counts:", EXPECTED_IMAGES)


# ============================================================
# 4. MATCH PAIRED RESULTS
# ============================================================

paired = pd.merge(
    simclr[
        [
            "seed",
            "training_images",
            "fraction",
            "test_accuracy",
            "macro_f1"
        ]
    ],
    supervised[
        [
            "seed",
            "training_images",
            "test_accuracy",
            "macro_f1"
        ]
    ],
    on=["seed", "training_images"],
    how="inner",
    suffixes=("_simclr", "_supervised"),
    validate="one_to_one"
)

paired["accuracy_difference"] = (
    paired["test_accuracy_simclr"]
    - paired["test_accuracy_supervised"]
)

paired["macro_f1_difference"] = (
    paired["macro_f1_simclr"]
    - paired["macro_f1_supervised"]
)

paired["fraction"] = paired["training_images"].map(FRACTION_LABELS)

paired = paired.sort_values(
    ["training_images", "seed"]
).reset_index(drop=True)

if len(paired) != 20:
    raise ValueError(
        f"Expected 20 matched configurations, found {len(paired)}. "
        "Check both input CSV files."
    )

paired_path = os.path.join(
    OUTPUT_DIR,
    "paired_seed_level_results.csv"
)

paired.to_csv(paired_path, index=False)

print("\nMatched paired configurations:", len(paired))
print("Paired results saved:", paired_path)


# ============================================================
# 5. DESCRIPTIVE STATISTICS AND PAIRED CONFIDENCE INTERVALS
# ============================================================

summary_rows = []
test_rows = []

for image_count in EXPECTED_IMAGES:

    group = paired[
        paired["training_images"] == image_count
    ].copy()

    simclr_acc = group["test_accuracy_simclr"].to_numpy()
    supervised_acc = group["test_accuracy_supervised"].to_numpy()

    simclr_f1 = group["macro_f1_simclr"].to_numpy()
    supervised_f1 = group["macro_f1_supervised"].to_numpy()

    differences = group["accuracy_difference"].to_numpy()

    n = len(differences)

    if n != 5:
        raise ValueError(
            f"Expected 5 paired seeds for {image_count} images; got {n}."
        )

    mean_difference = float(np.mean(differences))
    sd_difference = float(np.std(differences, ddof=1))

    standard_error = stats.sem(differences)

    t_critical = stats.t.ppf(
        1 - ALPHA / 2,
        df=n - 1
    )

    ci_lower = mean_difference - t_critical * standard_error
    ci_upper = mean_difference + t_critical * standard_error

    summary_rows.append({
        "fraction": FRACTION_LABELS[image_count],
        "training_images": image_count,
        "n_seeds": n,

        "simclr_accuracy_mean": np.mean(simclr_acc),
        "simclr_accuracy_sd": np.std(simclr_acc, ddof=1),

        "supervised_accuracy_mean": np.mean(supervised_acc),
        "supervised_accuracy_sd": np.std(supervised_acc, ddof=1),

        "accuracy_difference_mean": mean_difference,
        "accuracy_difference_sd": sd_difference,
        "accuracy_difference_ci_lower": ci_lower,
        "accuracy_difference_ci_upper": ci_upper,

        "simclr_macro_f1_mean": np.mean(simclr_f1),
        "simclr_macro_f1_sd": np.std(simclr_f1, ddof=1),

        "supervised_macro_f1_mean": np.mean(supervised_f1),
        "supervised_macro_f1_sd": np.std(supervised_f1, ddof=1),

        "macro_f1_difference_mean": np.mean(
            group["macro_f1_difference"]
        )
    })

    # Paired t-test
    t_statistic, t_pvalue = stats.ttest_rel(
        simclr_acc,
        supervised_acc
    )

    # Exact Wilcoxon signed-rank test
    try:
        wilcoxon_statistic, wilcoxon_pvalue = wilcoxon(
            differences,
            alternative="two-sided",
            method="exact"
        )
    except TypeError:
        # Compatibility with older SciPy versions
        wilcoxon_statistic, wilcoxon_pvalue = wilcoxon(
            differences,
            alternative="two-sided",
            mode="exact"
        )

    test_rows.append({
        "fraction": FRACTION_LABELS[image_count],
        "training_images": image_count,
        "n_paired_seeds": n,
        "mean_difference_simclr_minus_supervised": mean_difference,
        "paired_t_statistic": t_statistic,
        "paired_t_pvalue": t_pvalue,
        "wilcoxon_statistic": wilcoxon_statistic,
        "wilcoxon_exact_pvalue": wilcoxon_pvalue
    })


summary_df = pd.DataFrame(summary_rows)
tests_df = pd.DataFrame(test_rows)


# ============================================================
# 6. HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def holm_correction(pvalues):
    """Holm-Bonferroni adjusted p-values."""

    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)

    order = np.argsort(pvalues)
    adjusted = np.empty(m, dtype=float)

    running_max = 0.0

    for rank, original_index in enumerate(order):
        adjusted_value = (m - rank) * pvalues[original_index]
        running_max = max(running_max, adjusted_value)

        adjusted[original_index] = min(running_max, 1.0)

    return adjusted


tests_df["paired_t_holm_pvalue"] = holm_correction(
    tests_df["paired_t_pvalue"].to_numpy()
)

tests_df["wilcoxon_holm_pvalue"] = holm_correction(
    tests_df["wilcoxon_exact_pvalue"].to_numpy()
)

tests_df["wilcoxon_significant_after_holm"] = (
    tests_df["wilcoxon_holm_pvalue"] < ALPHA
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "fraction_comparison_summary.csv"
)

tests_path = os.path.join(
    OUTPUT_DIR,
    "paired_statistical_tests.csv"
)

summary_df.to_csv(summary_path, index=False)
tests_df.to_csv(tests_path, index=False)

print("\nDescriptive summary saved:", summary_path)
print("Statistical tests saved:", tests_path)


# ============================================================
# 7. PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)
print("COMPARATIVE ACCURACY RESULTS")
print("=" * 75)

for _, row in summary_df.iterrows():
    print(f"\nLabelled data: {row['fraction']}")
    print(
        f"SimCLR: {row['simclr_accuracy_mean']:.2f}% "
        f"+/- {row['simclr_accuracy_sd']:.2f}"
    )
    print(
        f"Supervised: {row['supervised_accuracy_mean']:.2f}% "
        f"+/- {row['supervised_accuracy_sd']:.2f}"
    )
    print(
        f"Paired difference: "
        f"{row['accuracy_difference_mean']:+.2f} percentage points"
    )
    print(
        f"95% paired CI: "
        f"[{row['accuracy_difference_ci_lower']:.2f}, "
        f"{row['accuracy_difference_ci_upper']:.2f}]"
    )

print("\n" + "=" * 75)
print("PAIRED STATISTICAL TESTS")
print("=" * 75)

print(
    tests_df[
        [
            "fraction",
            "paired_t_pvalue",
            "paired_t_holm_pvalue",
            "wilcoxon_exact_pvalue",
            "wilcoxon_holm_pvalue",
            "wilcoxon_significant_after_holm"
        ]
    ].to_string(index=False)
)


# ============================================================
# 8. PLOT 1: ACCURACY MEAN AND STANDARD DEVIATION
# ============================================================

x = np.arange(len(summary_df))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x - width / 2,
    summary_df["simclr_accuracy_mean"],
    width,
    yerr=summary_df["simclr_accuracy_sd"],
    capsize=5,
    label="SimCLR"
)

ax.bar(
    x + width / 2,
    summary_df["supervised_accuracy_mean"],
    width,
    yerr=summary_df["supervised_accuracy_sd"],
    capsize=5,
    label="Supervised"
)

ax.set_xlabel("Labelled training data")
ax.set_ylabel("Test accuracy (%)")
ax.set_title("Multi-Seed Data-Efficiency Comparison")
ax.set_xticks(x)
ax.set_xticklabels(summary_df["fraction"])
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    os.path.join(PLOT_DIR, "01_accuracy_comparison.png"),
    dpi=300
)

plt.close(fig)


# ============================================================
# 9. PLOT 2: PAIRED ACCURACY DIFFERENCES WITH 95% CI
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

means = summary_df["accuracy_difference_mean"].to_numpy()
lower = summary_df["accuracy_difference_ci_lower"].to_numpy()
upper = summary_df["accuracy_difference_ci_upper"].to_numpy()

yerr = np.vstack([
    means - lower,
    upper - means
])

ax.errorbar(
    x,
    means,
    yerr=yerr,
    fmt="o",
    capsize=6
)

ax.axhline(0, linestyle="--", linewidth=1)

ax.set_xticks(x)
ax.set_xticklabels(summary_df["fraction"])
ax.set_xlabel("Labelled training data")
ax.set_ylabel("SimCLR minus supervised accuracy (percentage points)")
ax.set_title("Paired Accuracy Differences with 95% t Confidence Intervals")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    os.path.join(PLOT_DIR, "02_paired_accuracy_differences.png"),
    dpi=300
)

plt.close(fig)


# ============================================================
# 10. PLOT 3: PER-SEED ACCURACY DIFFERENCES
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

for seed in EXPECTED_SEEDS:
    seed_data = paired[paired["seed"] == seed].sort_values(
        "training_images"
    )

    ax.plot(
        seed_data["fraction"],
        seed_data["accuracy_difference"],
        marker="o",
        label=f"Seed {seed}"
    )

ax.axhline(0, linestyle="--", linewidth=1)

ax.set_xlabel("Labelled training data")
ax.set_ylabel("SimCLR minus supervised accuracy (percentage points)")
ax.set_title("Per-Seed Accuracy Differences")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    os.path.join(PLOT_DIR, "03_per_seed_differences.png"),
    dpi=300
)

plt.close(fig)


# ============================================================
# 11. PLOT 4: MACRO F1 COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x - width / 2,
    summary_df["simclr_macro_f1_mean"],
    width,
    yerr=summary_df["simclr_macro_f1_sd"],
    capsize=5,
    label="SimCLR"
)

ax.bar(
    x + width / 2,
    summary_df["supervised_macro_f1_mean"],
    width,
    yerr=summary_df["supervised_macro_f1_sd"],
    capsize=5,
    label="Supervised"
)

ax.set_xlabel("Labelled training data")
ax.set_ylabel("Macro F1")
ax.set_title("Multi-Seed Macro F1 Comparison")
ax.set_xticks(x)
ax.set_xticklabels(summary_df["fraction"])
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    os.path.join(PLOT_DIR, "04_macro_f1_comparison.png"),
    dpi=300
)

plt.close(fig)


# ============================================================
# 12. RESEARCH SUMMARY
# ============================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "experiment_31_research_summary.txt"
)

with open(report_path, "w", encoding="utf-8") as f:

    f.write("EXPERIMENT 31: MULTI-SEED COMPARATIVE STATISTICAL ANALYSIS\n")
    f.write("=" * 70 + "\n\n")

    f.write("Research project:\n")
    f.write(
        "Evaluating Robust, Data-Efficient and Explainable "
        "Visual Representations through Self-Supervised Learning\n\n"
    )

    f.write("Experimental design:\n")
    f.write("- Five matched seeds: 11, 22, 33, 42, 55\n")
    f.write("- Four labelled-data fractions: 1%, 10%, 25%, 100%\n")
    f.write("- Twenty matched seed/fraction configurations\n")
    f.write("- Paired t-tests and exact Wilcoxon signed-rank tests\n")
    f.write("- Holm correction across four fraction-level comparisons\n")
    f.write("- Paired 95% t confidence intervals\n\n")

    f.write("COMPARATIVE RESULTS\n")
    f.write("-" * 70 + "\n")

    for _, row in summary_df.iterrows():

        f.write(f"\nLabelled fraction: {row['fraction']}\n")

        f.write(
            f"SimCLR accuracy: "
            f"{row['simclr_accuracy_mean']:.3f}% "
            f"+/- {row['simclr_accuracy_sd']:.3f}\n"
        )

        f.write(
            f"Supervised accuracy: "
            f"{row['supervised_accuracy_mean']:.3f}% "
            f"+/- {row['supervised_accuracy_sd']:.3f}\n"
        )

        f.write(
            f"Paired difference: "
            f"{row['accuracy_difference_mean']:+.3f} percentage points\n"
        )

        f.write(
            f"95% paired CI: "
            f"[{row['accuracy_difference_ci_lower']:.3f}, "
            f"{row['accuracy_difference_ci_upper']:.3f}]\n"
        )

    f.write("\n\nSTATISTICAL TEST RESULTS\n")
    f.write("-" * 70 + "\n")

    for _, row in tests_df.iterrows():

        f.write(f"\nFraction: {row['fraction']}\n")

        f.write(
            f"Paired t-test p-value: "
            f"{row['paired_t_pvalue']:.6f}\n"
        )

        f.write(
            f"Paired t-test Holm-adjusted p-value: "
            f"{row['paired_t_holm_pvalue']:.6f}\n"
        )

        f.write(
            f"Exact Wilcoxon p-value: "
            f"{row['wilcoxon_exact_pvalue']:.6f}\n"
        )

        f.write(
            f"Wilcoxon Holm-adjusted p-value: "
            f"{row['wilcoxon_holm_pvalue']:.6f}\n"
        )

        f.write(
            f"Paired t-test significant after Holm correction: "
            f"{row['paired_t_holm_pvalue'] < ALPHA}\n"
        )

        f.write(
            f"Wilcoxon significant after Holm correction: "
            f"{row['wilcoxon_holm_pvalue'] < ALPHA}\n"
        )

    f.write("\n\nMETHODOLOGICAL LIMITATIONS\n")
    f.write("-" * 70 + "\n")

    f.write(
        "1. Statistical comparisons use five paired seed-level results "
        "per labelled-data fraction. The sample size is small.\n"
    )

    f.write(
        "2. SimCLR pretraining uses all 50,000 CIFAR-10 training images "
        "without labels. Supervised models train from scratch using "
        "only the selected labelled subset.\n"
    )

    f.write(
        "3. Therefore, the comparison evaluates self-supervised "
        "pretraining plus linear probing against supervised-from-scratch "
        "training. It is not an equal-unlabelled-data-access comparison.\n"
    )

    f.write(
        "4. The paired tests compare seed-level runs. They do not "
        "establish causal superiority or generalization to other datasets.\n"
    )

    f.write(
        "5. Confidence intervals are based on a t distribution with "
        "four degrees of freedom.\n"
    )

    f.write(
        "6. The Wilcoxon exact p-values have limited resolution with "
        "only five paired observations.\n"
    )

    f.write(
        "7. Results should be interpreted alongside the experimental "
        "protocols and not as proof that either method is universally "
        "superior.\n"
    )

print("\nResearch summary saved:", report_path)


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT 31 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nOutput directory:")
print(os.path.abspath(OUTPUT_DIR))

print("\nGenerated files:")
print("- paired_seed_level_results.csv")
print("- fraction_comparison_summary.csv")
print("- paired_statistical_tests.csv")
print("- experiment_31_research_summary.txt")
print("- plots/01_accuracy_comparison.png")
print("- plots/02_paired_accuracy_differences.png")
print("- plots/03_per_seed_differences.png")
print("- plots/04_macro_f1_comparison.png")

print("\nTotal paired configurations:", len(paired))
print("Seeds:", EXPECTED_SEEDS)
print("Labelled-data fractions:", list(FRACTION_LABELS.values()))

print("\nExperiment 31 finished.")
