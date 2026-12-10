
"""
EXPERIMENT 34
PUBLICATION-QUALITY MULTI-SEED ROBUSTNESS VISUALIZATION

Inputs:
- Experiment 32 robustness results
- Experiment 32 severity and corruption summaries
- Experiment 33 paired statistical results

Outputs:
- Six publication-quality figures
- PNG (300 DPI) and PDF formats

No model training is performed.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(
    "results/multi_seed_validation/robustness_validation"
)

STAT_DIR = ROOT / "statistical_analysis"

OUTPUT_DIR = ROOT / "publication_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAIN_FILE = ROOT / "multiseed_robustness_results.csv"
SEVERITY_FILE = ROOT / "severity_summary.csv"
CORRUPTION_FILE = ROOT / "corruption_summary.csv"
STAT_FILE = STAT_DIR / "robustness_paired_statistical_results.csv"

MODELS = ["SimCLR", "Supervised"]

# =========================================================
# PLOT STYLE
# =========================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def save_figure(fig, name):
    """Save a figure in high-resolution PNG and PDF."""
    png_path = OUTPUT_DIR / f"{name}.png"
    pdf_path = OUTPUT_DIR / f"{name}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", png_path.name)
    print("Saved:", pdf_path.name)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )


def standardize_model_names(df):
    df = df.copy()

    df["model_type"] = (
        df["model_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "simclr": "SimCLR",
        "self-supervised": "SimCLR",
        "self_supervised": "SimCLR",
        "supervised": "Supervised",
        "supervised_resnet": "Supervised",
    }

    df["model_type"] = df["model_type"].replace(mapping)

    return df


def add_bar_labels(ax, bars, decimals=2):
    for bar in bars:
        value = bar.get_width()

        ax.text(
            value + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.{decimals}f}%",
            va="center",
            fontsize=8
        )


# =========================================================
# LOAD INPUT FILES
# =========================================================

print("=" * 75)
print("EXPERIMENT 34: ROBUSTNESS VISUALIZATION")
print("=" * 75)

for path in [
    MAIN_FILE,
    SEVERITY_FILE,
    CORRUPTION_FILE,
    STAT_FILE,
]:
    check_file(path)

main = pd.read_csv(MAIN_FILE)
severity = pd.read_csv(SEVERITY_FILE)
corruption = pd.read_csv(CORRUPTION_FILE)
statistics = pd.read_csv(STAT_FILE)

main = standardize_model_names(main)
severity = standardize_model_names(severity)
corruption = standardize_model_names(corruption)

print("\nInput files loaded successfully.")
print("Main records:", len(main))
print("Severity records:", len(severity))
print("Corruption records:", len(corruption))
print("Statistical records:", len(statistics))

# Convert numeric columns
for column in ["accuracy", "seed", "severity"]:
    if column in main.columns:
        main[column] = pd.to_numeric(
            main[column], errors="coerce"
        )

for column in ["mean", "std", "severity"]:
    if column in severity.columns:
        severity[column] = pd.to_numeric(
            severity[column], errors="coerce"
        )

for column in ["mean", "std"]:
    if column in corruption.columns:
        corruption[column] = pd.to_numeric(
            corruption[column], errors="coerce"
        )

# =========================================================
# IDENTIFY CLEAN AND CORRUPTION CONDITIONS
# =========================================================

condition = main["condition"].astype(str).str.lower().str.strip()

clean_mask = (
    condition.str.contains("clean", na=False)
    | main["corruption"].isna()
    | (main["corruption"].astype(str).str.lower() == "clean")
)

clean_data = main[clean_mask].copy()
corruption_data = main[~clean_mask].copy()

if clean_data.empty or corruption_data.empty:
    raise ValueError(
        "Could not identify clean and corruption records. "
        "Inspect the condition and corruption columns."
    )

if clean_data["model_type"].nunique() != 2:
    raise ValueError("Clean results do not contain both models.")

if corruption_data["model_type"].nunique() != 2:
    raise ValueError("Corruption results do not contain both models.")

print("\nClean records:", len(clean_data))
print("Corruption records:", len(corruption_data))

# =========================================================
# FIGURE 1: CLEAN VS CORRUPTION ACCURACY
# =========================================================

print("\nCreating Figure 1...")

clean_means = (
    clean_data.groupby("model_type")["accuracy"]
    .mean()
    .reindex(MODELS)
)

corruption_means = (
    corruption_data.groupby("model_type")["accuracy"]
    .mean()
    .reindex(MODELS)
)

x = np.arange(len(MODELS))
width = 0.34

fig, ax = plt.subplots(figsize=(8, 5))

bars1 = ax.bar(
    x - width / 2,
    clean_means.values,
    width,
    label="Clean accuracy"
)

bars2 = ax.bar(
    x + width / 2,
    corruption_means.values,
    width,
    label="Mean corruption accuracy"
)

ax.set_title(
    "Clean and Corruption Accuracy Across Five Seeds"
)

ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(MODELS)
ax.set_ylim(0, 105)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.2f}%",
            ha="center",
            fontsize=9
        )

fig.tight_layout()
save_figure(fig, "fig34_01_clean_vs_corruption_accuracy")

# =========================================================
# FIGURE 2: SEVERITY-WISE ROBUSTNESS
# =========================================================

print("\nCreating Figure 2...")

fig, ax = plt.subplots(figsize=(8, 5))

for model in MODELS:
    subset = severity[
        severity["model_type"] == model
    ].sort_values("severity")

    if len(subset) != 5:
        raise ValueError(
            f"Expected five severity levels for {model}."
        )

    ax.errorbar(
        subset["severity"],
        subset["mean"],
        yerr=subset["std"],
        marker="o",
        markersize=6,
        capsize=4,
        linewidth=2,
        label=model
    )

ax.set_title(
    "Robustness Across Corruption Severity Levels"
)

ax.set_xlabel("Corruption severity")
ax.set_ylabel("Mean accuracy (%)")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
ax.grid(alpha=0.25)

fig.tight_layout()
save_figure(fig, "fig34_02_severity_wise_robustness")

# =========================================================
# FIGURE 3: CORRUPTION-WISE ACCURACY
# =========================================================

print("\nCreating Figure 3...")

pivot = corruption.pivot(
    index="corruption",
    columns="model_type",
    values="mean"
)

pivot = pivot.reindex(
    columns=MODELS
).sort_values(
    by="Supervised",
    ascending=True
)

if pivot.isna().any().any():
    raise ValueError(
        "Missing model values in corruption-wise summary."
    )

fig, ax = plt.subplots(figsize=(11, 10))

y = np.arange(len(pivot))
height = 0.36

ax.barh(
    y - height / 2,
    pivot["SimCLR"],
    height,
    label="SimCLR"
)

ax.barh(
    y + height / 2,
    pivot["Supervised"],
    height,
    label="Supervised"
)

ax.set_yticks(y)
ax.set_yticklabels(
    [name.replace("_", " ") for name in pivot.index]
)

ax.set_xlabel("Mean accuracy (%)")
ax.set_title(
    "Accuracy Across 19 CIFAR-10-C Corruption Types"
)

ax.set_xlim(0, 105)
ax.legend(frameon=False)
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
save_figure(fig, "fig34_03_corruption_wise_accuracy")

# =========================================================
# FIGURE 4: FIVE-SEED VARIABILITY
# =========================================================

print("\nCreating Figure 4...")

seed_clean = (
    clean_data.groupby(["model_type", "seed"])["accuracy"]
    .mean()
    .reset_index()
)

seed_corruption = (
    corruption_data.groupby(["model_type", "seed"])["accuracy"]
    .mean()
    .reset_index()
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5),
    sharey=False
)

for ax, data, title in [
    (axes[0], seed_clean, "Clean accuracy"),
    (axes[1], seed_corruption, "Mean corruption accuracy"),
]:

    for model in MODELS:
        subset = data[
            data["model_type"] == model
        ].sort_values("seed")

    seed_labels = sorted(data["seed"].unique())
    seed_positions = np.arange(len(seed_labels))

    for model_index, model in enumerate(MODELS):
        subset = (
            data[data["model_type"] == model]
            .set_index("seed")
            .reindex(seed_labels)
            .reset_index()
        )

        offset = (
            model_index - (len(MODELS) - 1) / 2
        ) * 0.12

        ax.scatter(
            seed_positions + offset,
            subset["accuracy"],
            s=48,
            marker="o",
            label=model,
            alpha=0.9
        )

    ax.set_xticks(seed_positions)
    ax.set_xticklabels([str(seed) for seed in seed_labels])
    ax.set_title(title)
    ax.set_xlabel("Random seed (categorical)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

fig.suptitle(
    "Performance Variability Across Five Random Seeds",
    fontsize=14
)

fig.tight_layout()
save_figure(fig, "fig34_04_five_seed_variability")

# =========================================================
# FIGURE 5: PAIRED DIFFERENCES AND 95% CONFIDENCE INTERVALS
# =========================================================

print("\nCreating Figure 5...")

required_columns = [
    "metric",
    "mean_paired_difference_simclr_minus_supervised",
    "ci_95_lower",
    "ci_95_upper",
]

for column in required_columns:
    if column not in statistics.columns:
        raise ValueError(
            f"Missing statistical column: {column}"
        )

stat = statistics.copy()

stat["mean_paired_difference_simclr_minus_supervised"] = (
    pd.to_numeric(
        stat["mean_paired_difference_simclr_minus_supervised"],
        errors="coerce"
    )
)

stat["ci_95_lower"] = pd.to_numeric(
    stat["ci_95_lower"], errors="coerce"
)

stat["ci_95_upper"] = pd.to_numeric(
    stat["ci_95_upper"], errors="coerce"
)

stat = stat.dropna(
    subset=[
        "mean_paired_difference_simclr_minus_supervised",
        "ci_95_lower",
        "ci_95_upper",
    ]
)

stat = stat.iloc[::-1].reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9, 5))

positions = np.arange(len(stat))

means = stat[
    "mean_paired_difference_simclr_minus_supervised"
].values

lower = stat["ci_95_lower"].values
upper = stat["ci_95_upper"].values

ax.errorbar(
    means,
    positions,
    xerr=[
        means - lower,
        upper - means
    ],
    fmt="o",
    markersize=7,
    capsize=5,
    linewidth=2
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_yticks(positions)
ax.set_yticklabels(stat["metric"])
ax.set_xlabel(
    "Paired difference: SimCLR − Supervised (percentage points)"
)

ax.set_title(
    "Paired Model Differences with 95% Confidence Intervals"
)

ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
save_figure(fig, "fig34_05_paired_differences_confidence_intervals")

# =========================================================
# FIGURE 6: CLEAN-TO-CORRUPTION ACCURACY DROP
# =========================================================

print("\nCreating Figure 6...")

seed_clean_means = (
    clean_data.groupby(["model_type", "seed"])["accuracy"]
    .mean()
)

seed_corruption_means = (
    corruption_data.groupby(["model_type", "seed"])["accuracy"]
    .mean()
)

drop_rows = []

for model in MODELS:
    for seed in sorted(
        set(seed_clean_means.loc[model].index)
        & set(seed_corruption_means.loc[model].index)
    ):
        clean_value = seed_clean_means.loc[model, seed]
        corruption_value = seed_corruption_means.loc[model, seed]

        drop_rows.append({
            "model_type": model,
            "seed": seed,
            "accuracy_drop": clean_value - corruption_value
        })

drop_data = pd.DataFrame(drop_rows)

fig, ax = plt.subplots(figsize=(8, 5))

positions = np.arange(len(MODELS))
means = []
stds = []

for model in MODELS:
    values = drop_data.loc[
        drop_data["model_type"] == model,
        "accuracy_drop"
    ]

    means.append(values.mean())
    stds.append(values.std(ddof=1))

bars = ax.bar(
    positions,
    means,
    yerr=stds,
    capsize=5,
    width=0.55
)

ax.set_xticks(positions)
ax.set_xticklabels(MODELS)
ax.set_ylabel("Accuracy drop (percentage points)")
ax.set_title(
    "Clean-to-Corruption Accuracy Drop Across Five Seeds"
)
ax.grid(axis="y", alpha=0.25)

for bar, value, std in zip(bars, means, stds):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + std + 0.35,
        f"{value:.2f} pp",
        ha="center",
        fontsize=9
    )

ax.set_ylim(0, max(mean + std for mean, std in zip(means, stds)) + 2.0)

fig.tight_layout()
save_figure(fig, "fig34_06_accuracy_drop")

# =========================================================
# SAVE FIGURE DATA
# =========================================================

clean_corruption_table = pd.DataFrame({
    "model_type": MODELS,
    "clean_accuracy_mean": [
        clean_means[model] for model in MODELS
    ],
    "mean_corruption_accuracy": [
        corruption_means[model] for model in MODELS
    ],
})

clean_corruption_table.to_csv(
    OUTPUT_DIR / "figure_01_clean_corruption_data.csv",
    index=False
)

drop_data.to_csv(
    OUTPUT_DIR / "figure_06_accuracy_drop_data.csv",
    index=False
)

# =========================================================
# FINAL REPORT
# =========================================================

figure_files = list(OUTPUT_DIR.glob("fig34_*.png"))
pdf_files = list(OUTPUT_DIR.glob("fig34_*.pdf"))

summary = [
    "EXPERIMENT 34: ROBUSTNESS VISUALIZATION",
    "=" * 60,
    "",
    f"PNG figures generated: {len(figure_files)}",
    f"PDF figures generated: {len(pdf_files)}",
    "",
    "Figures:",
]

for path in sorted(figure_files):
    summary.append(path.name)

summary.extend([
    "",
    "All visualizations were generated from existing results.",
    "No model training was performed.",
])

(OUTPUT_DIR / "experiment_34_summary.txt").write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("EXPERIMENT 34 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nPNG figures:", len(figure_files))
print("PDF figures:", len(pdf_files))
print("Output directory:", OUTPUT_DIR)
