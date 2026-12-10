
import csv
import numpy as np

from pathlib import Path

# ============================================================
# EXPERIMENT 17
# STATISTICAL SIGNIFICANCE ANALYSIS
# ============================================================

INPUT_FILE = Path(
    "results/explainability/large_scale_validation/"
    "large_scale_results.csv"
)

OUTPUT_DIR = Path(
    "results/explainability/statistical_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BOOTSTRAP_ITERATIONS = 10000
PERMUTATION_ITERATIONS = 20000
SEED = 42

rng = np.random.default_rng(SEED)

print("=" * 70)
print("EXPLAINABILITY STATISTICAL SIGNIFICANCE ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD EXPERIMENT RESULTS
# ------------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input results not found: {INPUT_FILE}"
    )

rows = []

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        rows.append(row)

print("Loaded images:", len(rows))

if len(rows) < 2:
    raise RuntimeError(
        "At least two image observations are required."
    )

# ------------------------------------------------------------
# 2. CONVERT CSV VALUES TO NUMPY ARRAYS
# ------------------------------------------------------------

def get_metric(name):

    return np.array(
        [float(row[name]) for row in rows],
        dtype=np.float64
    )


metrics = {

    "gradcam_deletion": get_metric(
        "gradcam_deletion_zero_auc"
    ),

    "random_deletion": get_metric(
        "random_deletion_zero_auc"
    ),

    "gradcam_insertion": get_metric(
        "gradcam_insertion_zero_auc"
    ),

    "random_insertion": get_metric(
        "random_insertion_zero_auc"
    ),

    "gradcam_blur_deletion": get_metric(
        "gradcam_deletion_blur_auc"
    ),

    "gradcam_blur_insertion": get_metric(
        "gradcam_insertion_blur_auc"
    )

}

# ------------------------------------------------------------
# 3. BOOTSTRAP CONFIDENCE INTERVAL
# ------------------------------------------------------------

def bootstrap_ci(
    differences,
    iterations=BOOTSTRAP_ITERATIONS
):

    n = len(differences)

    bootstrap_means = np.empty(
        iterations,
        dtype=np.float64
    )

    for i in range(iterations):

        indices = rng.integers(
            0,
            n,
            size=n
        )

        bootstrap_means[i] = np.mean(
            differences[indices]
        )

    lower = np.percentile(
        bootstrap_means,
        2.5
    )

    upper = np.percentile(
        bootstrap_means,
        97.5
    )

    return lower, upper


# ------------------------------------------------------------
# 4. PAIRED PERMUTATION TEST
# ------------------------------------------------------------

def paired_permutation_test(
    differences,
    iterations=PERMUTATION_ITERATIONS
):

    observed = np.mean(differences)

    n = len(differences)

    count = 0

    for _ in range(iterations):

        signs = rng.choice(
            [-1.0, 1.0],
            size=n
        )

        permuted_mean = np.mean(
            differences * signs
        )

        if abs(permuted_mean) >= abs(observed):
            count += 1

    p_value = (
        count + 1
    ) / (
        iterations + 1
    )

    return p_value


# ------------------------------------------------------------
# 5. PAIRED EFFECT SIZE
# ------------------------------------------------------------

def cohens_d_paired(differences):

    standard_deviation = np.std(
        differences,
        ddof=1
    )

    if standard_deviation == 0:
        return 0.0

    return (
        np.mean(differences)
        / standard_deviation
    )


# ------------------------------------------------------------
# 6. COMPARE GRAD-CAM AGAINST RANDOM
# ------------------------------------------------------------

comparisons = [

    {
        "name": "Deletion AUC",
        "gradcam": "gradcam_deletion",
        "random": "random_deletion",
        "preferred": "lower"
    },

    {
        "name": "Insertion AUC",
        "gradcam": "gradcam_insertion",
        "random": "random_insertion",
        "preferred": "higher"
    }

]

statistical_results = []

print("\n" + "=" * 70)
print("PAIRED STATISTICAL COMPARISONS")
print("=" * 70)

for comparison in comparisons:

    gradcam = metrics[
        comparison["gradcam"]
    ]

    random = metrics[
        comparison["random"]
    ]

    # Positive difference is favourable for both comparisons:
    # deletion: random - Grad-CAM
    # insertion: Grad-CAM - random

    if comparison["preferred"] == "lower":

        differences = random - gradcam

    else:

        differences = gradcam - random

    mean_difference = np.mean(
        differences
    )

    standard_deviation = np.std(
        differences,
        ddof=1
    )

    ci_lower, ci_upper = bootstrap_ci(
        differences
    )

    p_value = paired_permutation_test(
        differences
    )

    effect_size = cohens_d_paired(
        differences
    )

    result = {

        "comparison": comparison["name"],

        "gradcam_mean": np.mean(gradcam),

        "random_mean": np.mean(random),

        "favourable_difference_mean": mean_difference,

        "difference_std": standard_deviation,

        "bootstrap_95_ci_lower": ci_lower,

        "bootstrap_95_ci_upper": ci_upper,

        "permutation_p_value": p_value,

        "paired_cohens_d": effect_size

    }

    statistical_results.append(result)

    print("\n", comparison["name"])

    print(
        "Grad-CAM mean:",
        round(np.mean(gradcam), 5)
    )

    print(
        "Random mean:",
        round(np.mean(random), 5)
    )

    print(
        "Favourable paired difference:",
        round(mean_difference, 5)
    )

    print(
        "95% bootstrap CI:",
        round(ci_lower, 5),
        "to",
        round(ci_upper, 5)
    )

    print(
        "Permutation p-value:",
        round(p_value, 6)
    )

    print(
        "Paired Cohen's d:",
        round(effect_size, 5)
    )


# ------------------------------------------------------------
# 7. CLASS-WISE ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CLASS-WISE ANALYSIS")
print("=" * 70)

class_results = []

for class_name in sorted(
    set(row["class"] for row in rows)
):

    class_rows = [
        row for row in rows
        if row["class"] == class_name
    ]

    gd = np.array([
        float(row["gradcam_deletion_zero_auc"])
        for row in class_rows
    ])

    rd = np.array([
        float(row["random_deletion_zero_auc"])
        for row in class_rows
    ])

    gi = np.array([
        float(row["gradcam_insertion_zero_auc"])
        for row in class_rows
    ])

    ri = np.array([
        float(row["random_insertion_zero_auc"])
        for row in class_rows
    ])

    deletion_advantage = np.mean(
        rd - gd
    )

    insertion_advantage = np.mean(
        gi - ri
    )

    class_results.append({

        "class": class_name,

        "number_of_images": len(class_rows),

        "gradcam_deletion_mean": np.mean(gd),

        "random_deletion_mean": np.mean(rd),

        "deletion_advantage": deletion_advantage,

        "gradcam_insertion_mean": np.mean(gi),

        "random_insertion_mean": np.mean(ri),

        "insertion_advantage": insertion_advantage

    })

    print("\nClass:", class_name)

    print(
        "Images:",
        len(class_rows)
    )

    print(
        "Deletion advantage:",
        round(deletion_advantage, 5)
    )

    print(
        "Insertion advantage:",
        round(insertion_advantage, 5)
    )


# ------------------------------------------------------------
# 8. SAVE STATISTICAL RESULTS
# ------------------------------------------------------------

statistics_file = (
    OUTPUT_DIR / "paired_statistical_results.csv"
)

with open(
    statistics_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=statistical_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(statistical_results)


class_file = (
    OUTPUT_DIR / "class_wise_results.csv"
)

with open(
    class_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=class_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(class_results)


# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STATISTICAL ANALYSIS COMPLETED")
print("=" * 70)

print("Images analysed:", len(rows))

print(
    "Bootstrap iterations:",
    BOOTSTRAP_ITERATIONS
)

print(
    "Permutation iterations:",
    PERMUTATION_ITERATIONS
)

print("\nOutput files:")

print(statistics_file)

print(class_file)

print("=" * 70)
