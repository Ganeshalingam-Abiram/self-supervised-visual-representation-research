
"""
EXPERIMENT 33
MULTI-SEED ROBUSTNESS STATISTICAL ANALYSIS

Compares SimCLR and Supervised models using paired seeds.
Uses Experiment 32 results. No model training is performed.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path("results/multi_seed_validation/robustness_validation")

INPUT_FILE = ROOT / "per_seed_overall_summary.csv"
OUTPUT_DIR = ROOT / "statistical_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SEEDS = [11, 22, 33, 42, 55]

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def normalize(name):
    return (
        str(name).lower()
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_column(columns, candidates):
    normalized = {normalize(c): c for c in columns}

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    for original in columns:
        name = normalize(original)
        if any(candidate in name for candidate in candidates):
            return original

    return None


def holm_correction(p_values):
    """Holm-Bonferroni adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(n)
    running_max = 0.0

    for rank, index in enumerate(order):
        value = (n - rank) * p_values[index]
        running_max = max(running_max, value)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


def paired_statistics(simclr, supervised):
    """Positive difference means SimCLR is higher."""
    simclr = np.asarray(simclr, dtype=float)
    supervised = np.asarray(supervised, dtype=float)

    differences = simclr - supervised
    n = len(differences)

    mean_diff = np.mean(differences)
    sd_diff = np.std(differences, ddof=1)
    se = sd_diff / np.sqrt(n)

    t_critical = stats.t.ppf(0.975, df=n - 1)
    ci_low = mean_diff - t_critical * se
    ci_high = mean_diff + t_critical * se

    if sd_diff == 0:
        t_stat, t_p = 0.0, 1.0
    else:
        result = stats.ttest_rel(simclr, supervised)
        t_stat, t_p = result.statistic, result.pvalue

    try:
        wilcoxon_result = stats.wilcoxon(
            differences,
            alternative="two-sided",
            method="exact"
        )
        w_stat = wilcoxon_result.statistic
        w_p = wilcoxon_result.pvalue
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    return {
        "n_seeds": n,
        "simclr_mean": np.mean(simclr),
        "supervised_mean": np.mean(supervised),
        "mean_paired_difference_simclr_minus_supervised": mean_diff,
        "difference_sd": sd_diff,
        "ci_95_lower": ci_low,
        "ci_95_upper": ci_high,
        "paired_t_statistic": t_stat,
        "paired_t_p_value": t_p,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_exact_p_value": w_p,
    }


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("=" * 75)
print("EXPERIMENT 33: MULTI-SEED ROBUSTNESS STATISTICAL ANALYSIS")
print("=" * 75)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print("\nInput file:", INPUT_FILE)
print("Rows:", len(df))
print("Columns:", list(df.columns))

# Detect required columns
seed_col = find_column(
    df.columns,
    ["seed", "random_seed"]
)

model_col = find_column(
    df.columns,
    ["model_type", "model", "method"]
)

clean_col = find_column(
    df.columns,
    ["clean_accuracy", "clean_acc"]
)

corruption_col = find_column(
    df.columns,
    [
        "mean_corruption_accuracy",
        "corruption_accuracy_mean",
        "corruption_accuracy",
    ]
)

drop_col = find_column(
    df.columns,
    ["accuracy_drop", "clean_to_corruption_drop", "corruption_drop"]
)

required = {
    "seed": seed_col,
    "model type": model_col,
    "clean accuracy": clean_col,
    "mean corruption accuracy": corruption_col,
    "accuracy drop": drop_col,
}

missing = [name for name, column in required.items() if column is None]

if missing:
    raise ValueError(
        "\nCould not identify required columns: "
        + ", ".join(missing)
        + "\nPlease share the displayed CSV column names."
    )

# Standardize columns
data = df[
    [seed_col, model_col, clean_col, corruption_col, drop_col]
].copy()

data.columns = [
    "seed",
    "model_type",
    "clean_accuracy",
    "mean_corruption_accuracy",
    "accuracy_drop",
]

data["model_type"] = data["model_type"].astype(str).str.lower().str.strip()

data["seed"] = pd.to_numeric(data["seed"], errors="coerce")

for column in [
    "clean_accuracy",
    "mean_corruption_accuracy",
    "accuracy_drop",
]:
    data[column] = pd.to_numeric(data[column], errors="coerce")

data = data.dropna()

# Recognize model labels
data["model_type"] = data["model_type"].replace({
    "self-supervised": "simclr",
    "self_supervised": "simclr",
    "ssl": "simclr",
    "supervised_resnet": "supervised",
})

data = data[
    data["model_type"].isin(["simclr", "supervised"])
]

print("\nDetected model types:")
print(data["model_type"].value_counts())

# ---------------------------------------------------------
# VALIDATE PAIRED SEEDS
# ---------------------------------------------------------

simclr = data[data["model_type"] == "simclr"].copy()
supervised = data[data["model_type"] == "supervised"].copy()

if simclr["seed"].duplicated().any():
    raise ValueError("Duplicate SimCLR seed records detected.")

if supervised["seed"].duplicated().any():
    raise ValueError("Duplicate Supervised seed records detected.")

paired = simclr.merge(
    supervised,
    on="seed",
    suffixes=("_simclr", "_supervised"),
    how="inner"
)

paired = paired.sort_values("seed")

if len(paired) != 5:
    raise ValueError(
        f"Expected five paired seeds, found {len(paired)}. "
        "Check the input CSV before proceeding."
    )

print("\nPaired seeds:", paired["seed"].astype(int).tolist())

# ---------------------------------------------------------
# PAIRED STATISTICAL TESTS
# ---------------------------------------------------------

metrics = [
    ("clean_accuracy", "Clean accuracy"),
    ("mean_corruption_accuracy", "Mean corruption accuracy"),
    ("accuracy_drop", "Clean-to-corruption accuracy drop"),
]

results = []

for metric, label in metrics:
    result = paired_statistics(
        paired[f"{metric}_simclr"],
        paired[f"{metric}_supervised"]
    )

    result["metric"] = label
    results.append(result)

results_df = pd.DataFrame(results)

# Holm correction separately for each test family
results_df["paired_t_holm_adjusted_p"] = holm_correction(
    results_df["paired_t_p_value"]
)

results_df["wilcoxon_holm_adjusted_p"] = holm_correction(
    results_df["wilcoxon_exact_p_value"]
)

results_df["t_test_significant_holm_0_05"] = (
    results_df["paired_t_holm_adjusted_p"] < 0.05
)

results_df["wilcoxon_significant_holm_0_05"] = (
    results_df["wilcoxon_holm_adjusted_p"] < 0.05
)

# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

results_path = OUTPUT_DIR / "robustness_paired_statistical_results.csv"
paired_path = OUTPUT_DIR / "paired_seed_comparison.csv"
summary_path = OUTPUT_DIR / "experiment_33_summary.txt"

results_df.to_csv(results_path, index=False)
paired.to_csv(paired_path, index=False)

# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

lines = [
    "EXPERIMENT 33: MULTI-SEED ROBUSTNESS STATISTICAL ANALYSIS",
    "=" * 65,
    "",
    "Five matched random seeds were compared.",
    "Positive paired differences indicate higher SimCLR values.",
    "",
    "IMPORTANT LIMITATIONS:",
    "- Only five paired seeds were evaluated.",
    "- Statistical power is limited.",
    "- Both paired t-test and exact Wilcoxon results are reported.",
    "- Holm correction is applied separately to each test family.",
    "- These results do not establish universal model superiority.",
    "",
]

for _, row in results_df.iterrows():
    lines.extend([
        row["metric"],
        "-" * 45,
        f"SimCLR mean: {row['simclr_mean']:.4f}",
        f"Supervised mean: {row['supervised_mean']:.4f}",
        (
            "Paired difference (SimCLR - Supervised): "
            f"{row['mean_paired_difference_simclr_minus_supervised']:.4f}"
        ),
        (
            "95% CI: "
            f"[{row['ci_95_lower']:.4f}, {row['ci_95_upper']:.4f}]"
        ),
        f"Paired t-test p: {row['paired_t_p_value']:.6f}",
        f"Paired t-test Holm p: {row['paired_t_holm_adjusted_p']:.6f}",
        f"Exact Wilcoxon p: {row['wilcoxon_exact_p_value']:.6f}",
        f"Wilcoxon Holm p: {row['wilcoxon_holm_adjusted_p']:.6f}",
        "",
    ])

summary_path.write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------
# DISPLAY
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("PAIRED STATISTICAL RESULTS")
print("=" * 75)

print(
    results_df[
        [
            "metric",
            "mean_paired_difference_simclr_minus_supervised",
            "ci_95_lower",
            "ci_95_upper",
            "paired_t_p_value",
            "paired_t_holm_adjusted_p",
            "wilcoxon_exact_p_value",
            "wilcoxon_holm_adjusted_p",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("EXPERIMENT 33 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nOutput directory:", OUTPUT_DIR)
print("1.", results_path.name)
print("2.", paired_path.name)
print("3.", summary_path.name)
