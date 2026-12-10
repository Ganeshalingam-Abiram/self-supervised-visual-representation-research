
# Evaluating Robust, Data-Efficient and Explainable Visual Representations through Self-Supervised Learning

## 1. Project Overview

This research investigates the robustness, data efficiency and explainability of visual representations learned through Self-Supervised Learning (SSL).

The primary experimental framework uses SimCLR with a ResNet-18 encoder and CIFAR-10.

The research extends the original workflow through:

- Multi-seed validation.
- Data-efficiency experiments.
- Corruption robustness evaluation.
- Supervised learning comparisons.
- Grad-CAM explainability.
- Explainability faithfulness evaluation.
- Statistical analysis.
- Publication-quality visualizations.

The project is intended to support academic research, PhD applications and potential peer-reviewed publication.

## 2. Research Objectives

The main objectives are:

1. Evaluate the robustness of self-supervised visual representations.
2. Investigate performance when only limited labeled data is available.
3. Compare SimCLR representations with supervised learning.
4. Examine model explanations using Grad-CAM.
5. Evaluate the faithfulness of visual explanations.
6. Assess experimental reliability through multiple random seeds and statistical analysis.


## 3. Research Dataset

### CIFAR-10

The primary dataset is CIFAR-10.

- Training images: 50,000.
- Test images: 10,000.
- Image dimensions: 32 × 32 × 3.
- Number of classes: 10.

### CIFAR-10-C

CIFAR-10-C is used to evaluate corruption robustness.

- Corruption types: 19.
- Severity levels: 5.
- Images per corruption type: 50,000.
- Images per severity level: 10,000.
- Corresponding labels: `labels.npy`.

The extracted dataset is located at:

`datasets/raw/CIFAR-10-C/CIFAR-10-C/`

## 4. Research Environment

The verified experimental environment:

| Component | Version |
|---|---|
| Python | 3.14.10 |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| NumPy | 2.5.4 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| CUDA availability | True |

The project uses a local Python virtual environment:

`.venv/`

## 5. Project Structure

```text
vision_foundation_research/
|
|-- datasets/
|   |-- raw/
|   |   |-- cifar-10-batches-py/
|   |   |-- CIFAR-10-C/
|   |-- processed/
|
|-- results/
|   |-- augmentation/
|   |-- checkpoints/
|   |-- comparative_data_efficiency/
|   |-- comparative_robustness_analysis/
|   |-- dataset_exploration/
|   |-- explainability/
|   |-- figures/
|   |-- logs/
|   |-- multi_seed_validation/
|   |-- robustness_statistical_analysis/
|   |-- supervised_baseline/
|   |-- tables/
|
|-- models/
|-- notebooks/
|-- paper/
|-- src/
|
|-- numbered experiment scripts (01–34)
|-- README.md
```

Note: The `src`, `models`, `notebooks` and `paper` directories are currently reserved folders; the experiment scripts are located in the project root.

## 6. Experimental Workflow

The research workflow includes:

1. Dataset exploration and visualization.
2. Image augmentation.
3. SimCLR model implementation.
4. Contrastive loss implementation.
5. SimCLR pretraining.
6. Linear evaluation.
7. Data-efficiency evaluation.
8. CIFAR-10-C verification.
9. Corruption robustness evaluation.
10. Grad-CAM explainability.
11. Explainability faithfulness evaluation.
12. Large-scale explainability validation.
13. Supervised ResNet-18 training.
14. Comparative statistical analysis.
15. Multi-seed validation.
16. Publication figure generation.
```

## 7. Multi-Seed Experimental Protocol

The multi-seed experiments use five random seeds:

`[11, 22, 33, 42, 55]`

Data-efficiency experiments evaluate four labeled-data fractions:

- 1%
- 10%
- 25%
- 100%

Statistical analyses include descriptive statistics, paired comparisons, confidence intervals and multiple-comparison correction where applicable.

## 8. Selected Experimental Results

### Clean and corruption accuracy

| Metric | SimCLR | Supervised ResNet-18 |
|---|---:|---:|
| Mean clean accuracy | 71.182% | 94.388% |
| Mean corruption accuracy | 56.281% | 73.682% |
| Mean accuracy drop | 14.901 pp | 20.706 pp |

Mean corruption accuracy is the arithmetic mean across 19 corruption types and five severity levels. It is not the official CIFAR-10-C mean Corruption Error (mCE).

### SimCLR linear evaluation

- Mean test accuracy: 71.182%.
- Standard deviation across five seeds: 1.360 percentage points.
- 95% confidence interval: 69.494%–72.870%.

These results should be interpreted within the stated dataset and evaluation protocols.
```

## 9. Methodological Limitations

- The multi-seed experiments use five random seeds.
- SimCLR uses unlabeled CIFAR-10 images during pretraining, whereas supervised learning uses labeled training data.
- The compared training protocols are not identical.
- Mean corruption accuracy is not official CIFAR-10-C mCE.
- Results on CIFAR-10 and CIFAR-10-C do not establish generalization to all datasets or real-world domains.
- Explainability results depend on the selected attribution and faithfulness evaluation protocols.
- The relationship between shared data-efficiency subsets and the linear-evaluation validation pool requires transparent reporting.

These limitations should be reported transparently in the research manuscript.
```

## 10. Running the Experiments

Open PowerShell in the project directory.

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Check Python:

```powershell
python --version
```

Check CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Run an individual experiment using its Python script. For example:

```powershell
python .\32_multiseed_robustness_validation.py
```

Experiments may require considerable time, GPU memory and disk space. Check dataset paths, script configuration and checkpoint availability before execution.

**Important:** The robustness validation script initializes its output CSV at the beginning of a run. An interrupted run cannot automatically resume.
```

## 11. Reproducibility

For reproducibility:

- Preserve the original experiment scripts.
- Record random seeds and experiment configurations.
- Retain model checkpoints and result CSV files.
- Preserve shared data subsets.
- Report means and standard deviations across seeds.
- Document software and hardware environments.
- Do not report incomplete experiments as completed.

## 12. Current Research Status

The project contains implemented experiments, multi-seed evaluations, robustness analyses, explainability evaluations, statistical outputs and publication figures.

The central research manuscript, consolidated project documentation and final publication preparation remain to be completed.

This README describes the current implementation and should be updated when the research workflow or results change.

---

**Research Title:**

Evaluating Robust, Data-Efficient and Explainable Visual Representations through Self-Supervised Learning
```
## 10. Running the Experiments

Open PowerShell in the project directory.

### Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Check Python

```powershell
python --version
```

### Check CUDA availability

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Run an individual experiment

For example:

```powershell
python .\32_multiseed_robustness_validation.py
```

Experiments may require considerable time, GPU memory and disk space. Check dataset paths, script configuration and checkpoint availability before execution.

**Important:** The robustness validation script initializes its output CSV at the beginning of a run. An interrupted run cannot automatically resume.