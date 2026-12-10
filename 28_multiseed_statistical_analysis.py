
# ============================================================
# EXPERIMENT 28
# MULTI-SEED STATISTICAL ANALYSIS
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_DIR = "./results/multi_seed_validation/linear_evaluation"

OUTPUT_DIR = (
    "./results/multi_seed_validation/statistical_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

INPUT_FILE = os.path.join(
    INPUT_DIR,
    "multiseed_linear_results.csv"
)

# ============================================================
# 2. LOAD RESULTS
# ============================================================

print("=" * 70)
print("EXPERIMENT 28: MULTI-SEED STATISTICAL ANALYSIS")
print("=" * 70)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "seed",
    "test_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "test_loss"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

if len(df) != 5:
    raise ValueError(
        f"Expected 5 seed results, found {len(df)}"
    )

if df["seed"].nunique() != 5:
    raise ValueError(
        "Duplicate seed results detected."
    )

df = df.sort_values("seed").reset_index(drop=True)

print("\nLoaded results:")
print(df.to_string(index=False))

# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

metrics = [
    "test_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "test_loss"
]

summary_rows = []

for metric in metrics:

    values = df[metric].astype(float).to_numpy()

    mean = np.mean(values)

    std = np.std(values, ddof=1)

    minimum = np.min(values)

    maximum = np.max(values)

    median = np.median(values)

    standard_error = stats.sem(values)

    t_critical = stats.t.ppf(
        0.975,
        df=len(values) - 1
    )

    ci_lower = mean - t_critical * standard_error

    ci_upper = mean + t_critical * standard_error

    summary_rows.append({

        "metric": metric,

        "mean": mean,

        "standard_deviation": std,

        "standard_error": standard_error,

        "median": median,

        "minimum": minimum,

        "maximum": maximum,

        "range": maximum - minimum,

        "ci_95_lower": ci_lower,

        "ci_95_upper": ci_upper

    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "descriptive_statistics.csv"
    ),
    index=False
)

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)

print(summary_df.to_string(index=False))

# ============================================================
# 4. CONFIDENCE INTERVAL FOR TEST ACCURACY
# ============================================================

accuracy_values = df["test_accuracy"].to_numpy(dtype=float)

accuracy_mean = np.mean(accuracy_values)

accuracy_std = np.std(
    accuracy_values,
    ddof=1
)

accuracy_sem = stats.sem(accuracy_values)

t_critical = stats.t.ppf(
    0.975,
    df=len(accuracy_values) - 1
)

ci_lower = accuracy_mean - t_critical * accuracy_sem

ci_upper = accuracy_mean + t_critical * accuracy_sem

print("\nTest accuracy:")
print(f"Mean: {accuracy_mean:.4f}%")
print(f"Standard deviation: {accuracy_std:.4f}")
print(f"95% t-confidence interval: [{ci_lower:.4f}, {ci_upper:.4f}]")

# ============================================================
# 5. SEED VARIABILITY ANALYSIS
# ============================================================

best_row = df.loc[
    df["test_accuracy"].idxmax()
]

worst_row = df.loc[
    df["test_accuracy"].idxmin()
]

variability = {

    "number_of_seeds": len(df),

    "best_seed": int(best_row["seed"]),

    "best_accuracy": float(best_row["test_accuracy"]),

    "worst_seed": int(worst_row["seed"]),

    "worst_accuracy": float(worst_row["test_accuracy"]),

    "accuracy_range": float(
        accuracy_values.max() - accuracy_values.min()
    ),

    "coefficient_of_variation_percent": float(
        accuracy_std / accuracy_mean * 100
    )

}

variability_df = pd.DataFrame([variability])

variability_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "seed_variability_analysis.csv"
    ),
    index=False
)

print("\nSeed variability:")
print(variability_df.to_string(index=False))

# ============================================================
# 6. PER-SEED PERFORMANCE TABLE
# ============================================================

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "per_seed_performance.csv"
    ),
    index=False
)

# ============================================================
# 7. ACCURACY DISTRIBUTION PLOT
# ============================================================

plt.figure(figsize=(9, 6))

plt.boxplot(
    accuracy_values,
    patch_artist=False
)

plt.scatter(
    np.ones(len(accuracy_values)),
    accuracy_values,
    marker="o",
    label="Individual seeds"
)

plt.axhline(
    accuracy_mean,
    linestyle="--",
    label=f"Mean = {accuracy_mean:.2f}%"
)

plt.ylabel("Test Accuracy (%)")

plt.title(
    "SimCLR Linear Evaluation: Five-Seed Accuracy Distribution"
)

plt.xticks([1], ["SimCLR"])

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "accuracy_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 8. PER-SEED ACCURACY BAR CHART
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["seed"].astype(str),
    df["test_accuracy"]
)

plt.axhline(
    accuracy_mean,
    linestyle="--",
    label=f"Mean = {accuracy_mean:.2f}%"
)

plt.ylabel("Test Accuracy (%)")

plt.xlabel("Random Seed")

plt.title(
    "SimCLR Test Accuracy Across Five Random Seeds"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "per_seed_accuracy.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 9. MACRO F1 DISTRIBUTION
# ============================================================

f1_values = df["macro_f1"].to_numpy(dtype=float)

f1_mean = np.mean(f1_values)

plt.figure(figsize=(10, 6))

plt.bar(
    df["seed"].astype(str),
    f1_values
)

plt.axhline(
    f1_mean,
    linestyle="--",
    label=f"Mean Macro F1 = {f1_mean:.4f}"
)

plt.ylabel("Macro F1")

plt.xlabel("Random Seed")

plt.title(
    "Macro F1 Across Five SimCLR Seeds"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "macro_f1_comparison.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 10. FINAL RESEARCH SUMMARY
# ============================================================

summary_text = f"""
MULTI-SEED SIMCLR LINEAR EVALUATION
STATISTICAL ANALYSIS

Number of independent pretraining seeds: {len(df)}

Random seeds:
{df['seed'].tolist()}

TEST ACCURACY
Mean: {accuracy_mean:.4f}%
Standard deviation: {accuracy_std:.4f}
95% t-confidence interval:
[{ci_lower:.4f}%, {ci_upper:.4f}%]

MACRO F1
Mean: {f1_mean:.6f}
Standard deviation: {np.std(f1_values, ddof=1):.6f}

BEST SEED
Seed: {int(best_row['seed'])}
Accuracy: {best_row['test_accuracy']:.4f}%

LOWEST-PERFORMING SEED
Seed: {int(worst_row['seed'])}
Accuracy: {worst_row['test_accuracy']:.4f}%

ACCURACY RANGE
{accuracy_values.max() - accuracy_values.min():.4f} percentage points

INTERPRETATION
The results describe performance variability across five
SimCLR pretraining seeds under the same evaluation protocol.

The confidence interval is a t-based interval across the
five seed-level test accuracies. It describes uncertainty
in the mean across these runs, not uncertainty across
individual test images.

Only five seeds were evaluated, so estimates remain
relatively uncertain.

No claim of statistical superiority over another model
is made in this experiment.
"""

summary_file = os.path.join(
    OUTPUT_DIR,
    "research_statistical_summary.txt"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(summary_text)

# ============================================================
# 11. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 28 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFinal test accuracy:")
print(
    f"{accuracy_mean:.2f}% ± {accuracy_std:.2f}%"
)

print(
    f"95% t-CI: [{ci_lower:.2f}%, {ci_upper:.2f}%]"
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)
