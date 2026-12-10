
"""
EXPERIMENT 24: COMPARATIVE DATA-EFFICIENCY ANALYSIS

Compares SimCLR and supervised learning using completed CSV results.
No model training is performed.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

SIMCLR_FILE = ROOT / "results" / "data_efficiency_results.csv"

SUPERVISED_FILE = (
    ROOT / "results" / "supervised_baseline"
    / "data_efficiency"
    / "supervised_data_efficiency_results.csv"
)

OUTPUT_DIR = ROOT / "results" / "comparative_data_efficiency"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FRACTION_ORDER = ["1%", "10%", "25%", "100%"]


print("=" * 70)
print("EXPERIMENT 24: COMPARATIVE DATA-EFFICIENCY ANALYSIS")
print("=" * 70)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

if not SIMCLR_FILE.exists():
    raise FileNotFoundError(f"SimCLR file missing: {SIMCLR_FILE}")

if not SUPERVISED_FILE.exists():
    raise FileNotFoundError(
        f"Supervised file missing: {SUPERVISED_FILE}"
    )

simclr = pd.read_csv(SIMCLR_FILE)
supervised = pd.read_csv(SUPERVISED_FILE)

print("\nSimCLR columns:", list(simclr.columns))
print("Supervised columns:", list(supervised.columns))


# ------------------------------------------------------------
# STANDARDIZE SIMCLR COLUMNS
# ------------------------------------------------------------

simclr = simclr.rename(
    columns={
        "label_fraction": "fraction",
        "labelled_images": "num_training_images",
        "macro_f1": "simclr_macro_f1",
        "test_accuracy": "simclr_accuracy",
    }
)

# Convert fractions such as 0.01 and 0.10 into percentage labels.
simclr["fraction"] = (
    simclr["fraction"].astype(float) * 100
).map(lambda x: f"{x:g}%")


# ------------------------------------------------------------
# STANDARDIZE SUPERVISED COLUMNS
# ------------------------------------------------------------

supervised = supervised.rename(
    columns={
        "test_accuracy": "supervised_accuracy",
        "macro_f1": "supervised_macro_f1",
    }
)


# ------------------------------------------------------------
# VALIDATE COLUMNS
# ------------------------------------------------------------

simclr_required = {
    "fraction",
    "num_training_images",
    "simclr_accuracy",
    "simclr_macro_f1",
}

supervised_required = {
    "fraction",
    "num_training_images",
    "supervised_accuracy",
    "supervised_macro_f1",
}

if not simclr_required.issubset(simclr.columns):
    raise ValueError(
        f"Missing SimCLR columns: {simclr_required - set(simclr.columns)}"
    )

if not supervised_required.issubset(supervised.columns):
    raise ValueError(
        "Missing supervised columns: "
        f"{supervised_required - set(supervised.columns)}"
    )


# ------------------------------------------------------------
# MERGE
# ------------------------------------------------------------

comparison = pd.merge(
    simclr[
        [
            "fraction",
            "num_training_images",
            "simclr_accuracy",
            "simclr_macro_f1",
        ]
    ],
    supervised[
        [
            "fraction",
            "num_training_images",
            "supervised_accuracy",
            "supervised_macro_f1",
        ]
    ],
    on=["fraction", "num_training_images"],
    how="inner",
    validate="one_to_one",
)

comparison["fraction"] = pd.Categorical(
    comparison["fraction"],
    categories=FRACTION_ORDER,
    ordered=True,
)

comparison = comparison.sort_values("fraction").reset_index(drop=True)

if len(comparison) != 4:
    raise ValueError(
        f"Expected 4 matching fractions, found {len(comparison)}"
    )


# ------------------------------------------------------------
# CALCULATE DIFFERENCES
# ------------------------------------------------------------

comparison["accuracy_difference_pp"] = (
    comparison["simclr_accuracy"]
    - comparison["supervised_accuracy"]
)

comparison["macro_f1_difference"] = (
    comparison["simclr_macro_f1"]
    - comparison["supervised_macro_f1"]
)

comparison["higher_accuracy_model"] = np.select(
    [
        comparison["accuracy_difference_pp"] > 0,
        comparison["accuracy_difference_pp"] < 0,
    ],
    ["SimCLR", "Supervised"],
    default="Tie",
)


# ------------------------------------------------------------
# DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("COMPARATIVE DATA-EFFICIENCY RESULTS")
print("=" * 70)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ------------------------------------------------------------
# SAVE CSV
# ------------------------------------------------------------

comparison["fraction"] = comparison["fraction"].astype(str)

comparison.to_csv(
    OUTPUT_DIR / "comparative_data_efficiency_results.csv",
    index=False,
)


# ------------------------------------------------------------
# GRAPH 1: ACCURACY
# ------------------------------------------------------------

x = np.arange(len(comparison))

plt.figure(figsize=(10, 6))

plt.plot(
    x,
    comparison["simclr_accuracy"],
    marker="o",
    linewidth=2,
    label="SimCLR frozen encoder",
)

plt.plot(
    x,
    comparison["supervised_accuracy"],
    marker="s",
    linewidth=2,
    label="Supervised from scratch",
)

plt.xticks(x, comparison["fraction"])
plt.xlabel("Labelled training data")
plt.ylabel("Test accuracy (%)")
plt.title("Comparative Data-Efficiency: Test Accuracy")
plt.ylim(0, 100)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_accuracy_comparison.png",
    dpi=300,
)
plt.close()


# ------------------------------------------------------------
# GRAPH 2: MACRO F1
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    x,
    comparison["simclr_macro_f1"] * 100,
    marker="o",
    linewidth=2,
    label="SimCLR frozen encoder",
)

plt.plot(
    x,
    comparison["supervised_macro_f1"] * 100,
    marker="s",
    linewidth=2,
    label="Supervised from scratch",
)

plt.xticks(x, comparison["fraction"])
plt.xlabel("Labelled training data")
plt.ylabel("Macro F1 (%)")
plt.title("Comparative Data-Efficiency: Macro F1")
plt.ylim(0, 100)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_macro_f1_comparison.png",
    dpi=300,
)
plt.close()


# ------------------------------------------------------------
# GRAPH 3: ACCURACY DIFFERENCE
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    x,
    comparison["accuracy_difference_pp"],
)

plt.axhline(0, linewidth=1)
plt.xticks(x, comparison["fraction"])
plt.xlabel("Labelled training data")
plt.ylabel("SimCLR minus supervised (percentage points)")
plt.title("Accuracy Difference Between Learning Approaches")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_accuracy_difference.png",
    dpi=300,
)
plt.close()


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

summary = pd.DataFrame(
    {
        "metric": [
            "Number of data fractions",
            "SimCLR accuracy wins",
            "Supervised accuracy wins",
            "Tied results",
            "Mean SimCLR accuracy",
            "Mean supervised accuracy",
        ],
        "value": [
            len(comparison),
            int((comparison["accuracy_difference_pp"] > 0).sum()),
            int((comparison["accuracy_difference_pp"] < 0).sum()),
            int((comparison["accuracy_difference_pp"] == 0).sum()),
            comparison["simclr_accuracy"].mean(),
            comparison["supervised_accuracy"].mean(),
        ],
    }
)

summary.to_csv(
    OUTPUT_DIR / "comparative_data_efficiency_summary.csv",
    index=False,
)


# ------------------------------------------------------------
# RESEARCH INTERPRETATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("RESEARCH INTERPRETATION")
print("=" * 70)

for _, row in comparison.iterrows():
    print(
        f"{row['fraction']}: {row['higher_accuracy_model']} "
        f"has higher accuracy; "
        f"SimCLR - supervised = "
        f"{row['accuracy_difference_pp']:+.2f} percentage points"
    )

print("\nMETHODOLOGICAL LIMITATIONS:")
print(
    "SimCLR pretraining uses all 50,000 training images "
    "without labels."
)
print(
    "Supervised models are trained from scratch using "
    "only the labelled subset."
)
print(
    "The protocols are therefore not perfectly matched."
)
print(
    "Results represent one training seed; multiple seeds "
    "are needed for stronger evidence."
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nGENERATED FILES:")
for file_path in sorted(OUTPUT_DIR.iterdir()):
    print(" -", file_path.name)

print("\nEXPERIMENT 24 COMPLETED SUCCESSFULLY")
print("=" * 70)
