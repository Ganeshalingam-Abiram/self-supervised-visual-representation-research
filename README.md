# Evaluating Robust, Data-Efficient and Explainable Visual Representations through Self-Supervised Learning

## 1. Project Overview

This research investigates the robustness, data efficiency and explainability of visual representations learned through Self-Supervised Learning (SSL).

The primary experimental framework uses **SimCLR with a ResNet-18 encoder**, trained on CIFAR-10. The learned representations are evaluated through linear evaluation, data-efficiency experiments, corruption robustness analysis and explainability experiments.

A supervised ResNet-18 model is used as a comparative baseline.

The research focuses on three main questions:

1. How robust are self-supervised visual representations under image corruptions?
2. How effectively can these representations support classification when only limited labelled data is available?
3. How explainable and faithful are the visual features learned by self-supervised models?

The project uses repeated experiments, multiple random seeds, statistical analysis and publication-oriented visualisations.

## 2. Research Objectives

The main objectives are:

- Evaluate the quality of visual representations learned through SimCLR.
- Investigate classification performance under different labelled-data availability levels.
- Compare self-supervised and supervised learning approaches.
- Evaluate robustness under common image corruptions.
- Investigate representation explainability using Grad-CAM and faithfulness metrics.
- Assess experimental variability using multiple random seeds.
- Produce reproducible experimental results and statistical analyses.

## 3. Dataset

### CIFAR-10

The main dataset is CIFAR-10.

| Property | Description |
|---|---|
| Training images | 50,000 |
| Test images | 10,000 |
| Image dimensions | 32 x 32 |
| Colour channels | 3 |
| Number of classes | 10 |
| Training labels | Available for supervised experiments |

### CIFAR-10-C

CIFAR-10-C is used to evaluate corruption robustness.

The dataset contains 19 corruption types, each evaluated at five severity levels.

The corruption evaluation covers 95 corruption-severity conditions.

Dataset location:

`datasets/raw/CIFAR-10-C/CIFAR-10-C/`

The datasets are not included in this GitHub repository because of their storage requirements. Users must obtain the datasets separately and place them in the expected directories.

## 4. Research Environment

The verified experimental environment is:

| Component | Version / Specification |
|---|---|
| Operating system | Windows |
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
| CUDA-enabled PyTorch build | CUDA 12.6 |

The experiments were conducted using a local Python virtual environment:

`.venv/`

### Recreating the Windows Environment

**Prerequisites**

- Windows 10 or later
- Python 3.14
- Git
- NVIDIA GPU with a compatible driver (for GPU acceleration)

**Step 1. Clone the repository**

```powershell
git clone https://github.com/Ganeshalingam-Abiram/self-supervised-visual-representation-research.git
```

**Step 2. Enter the project directory**

```powershell
cd self-supervised-visual-representation-research
```

**Step 3. Create a virtual environment**

```powershell
py -3.14 -m venv .venv
```

**Step 4. Activate the environment**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Step 5. Install the listed dependencies**

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Step 6. Install the compatible PyTorch and Torchvision builds**

The research environment was verified with PyTorch 2.14.1+cu126 and Torchvision 0.29.1+cu126.

Use the official PyTorch installation selector to choose the compatible installation command:

https://pytorch.org/get-started/locally/

**Step 7. Verify the installation**

```powershell
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

GPU acceleration requires a compatible NVIDIA driver and CUDA-enabled PyTorch build.

**Important:** Always activate `.venv` before installing dependencies or running experiments. The dependency installation and PyTorch installation are separate steps.

## 5. Project Structure

The repository is organised into experiment scripts, datasets, results and research documentation.

```text
vision_foundation_research/
|
|-- .gitignore
|-- README.md
|-- requirements.txt
|
|-- 01_dataset_exploration.py
|-- 02_dataset_visualization.py
|-- 03_image_augmentation.py
|-- 04_simclr_model.py
|-- 05_contrastive_loss.py
|-- 06_simclr_training.py
|-- 07_simclr_full_pretraining.py
|
|-- datasets/
|   |-- raw/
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
```

The repository also contains additional experiment scripts for data-efficiency evaluation, multi-seed validation, robustness analysis, explainability, statistical testing and figure generation.

Some directories and generated files may be created during experiment execution.

## 6. Methodology

### 6.1 Self-Supervised Learning: SimCLR

SimCLR is used as the primary self-supervised learning framework.

The model uses a ResNet-18 encoder adapted for CIFAR-10 image dimensions.

The architecture includes:

- A modified ResNet-18 convolutional stem.
- A feature encoder.
- A projection head.
- A contrastive learning objective.

The training framework uses two augmented views of each image and the Normalized Temperature-scaled Cross Entropy (NT-Xent) loss.

### 6.2 SimCLR Training Configuration

| Parameter | Value |
|---|---:|
| Encoder | ResNet-18 |
| Batch size | 64 |
| Pretraining epochs | 50 |
| Learning rate | 0.0003 |
| Temperature | 0.5 |
| Projection dimension | 128 |
| Weight decay | 0.0001 |
| Learning-rate scheduler | Cosine |
| Mixed precision | AMP |

The augmentation pipeline includes random resized cropping, horizontal flipping, colour jitter and random grayscale conversion.

### 6.3 Supervised Baseline

A supervised ResNet-18 model is used as the comparative baseline.

The supervised model is trained using labelled CIFAR-10 images and evaluated under the same broad classification and corruption-evaluation framework.

### 6.4 Linear Evaluation

Linear evaluation is used to assess the quality of learned representations.

A linear classifier is trained on frozen encoder features. The 50,000 CIFAR-10 training images are divided into:

- 45,000 images for linear-classifier training.
- 5,000 images for validation and model selection.

The split is stratified by class and uses validation seed `2026`. The official 10,000-image CIFAR-10 test set is kept separate for final evaluation.

The evaluation uses five random seeds:

`[11, 22, 33, 42, 55]`

### 6.5 Data-Efficiency Evaluation

The data-efficiency experiments investigate classification performance under different labelled-data availability levels.

The evaluated fractions are:

- 1%
- 10%
- 25%
- 100%

Five random seeds are used, with shared, stratified subsets generated from the full 50,000-image CIFAR-10 training set.

The number of labelled training images is:

| Labelled fraction | Number of images |
|---|---:|
| 1% | 500 |
| 10% | 5,000 |
| 25% | 12,500 |
| 100% | 50,000 |

The data-efficiency experiments use the selected subsets for training and the official 10,000-image CIFAR-10 test set for final evaluation. They do not use the 5,000-image linear-evaluation validation partition for model selection.

Consequently, some images selected for data-efficiency experiments also belong to the linear-evaluation validation partition. This is a difference between the data protocols used across experiments; it does not, by itself, indicate test-set leakage.

### 6.6 Corruption Robustness

Robustness is evaluated using CIFAR-10-C.

The evaluation includes:

- 19 corruption types.
- Five severity levels.
- 95 corruption-severity conditions.
- Five random seeds for each model.

Clean accuracy, mean corruption accuracy, accuracy drop and severity-wise performance are analysed.

Mean corruption accuracy in this project is the arithmetic mean across the 95 corruption-severity conditions. It is not presented as the official CIFAR-10-C mean Corruption Error (mCE).

### 6.7 Explainability

Grad-CAM is used to investigate model attention and visual explanations.

Explainability evaluation includes visual inspection and quantitative faithfulness experiments, including deletion and insertion metrics.

The results are interpreted within the limitations of the selected attribution and evaluation protocols.

## 7. Experimental Results

The following results are from the completed experiments currently available in the project.

### 7.1 Clean Classification and Corruption Robustness

| Metric | SimCLR | Supervised |
|---|---:|---:|
| Clean accuracy | 71.182% | 94.388% |
| Mean corruption accuracy | 56.281% | 73.682% |
| Accuracy drop | 14.901 pp | 20.706 pp |

The supervised model achieves higher absolute accuracy on both clean and corrupted images.

SimCLR shows a smaller absolute accuracy drop under the evaluated corruptions. However, this does not establish general superiority in robustness.

### 7.2 Multi-Seed Linear Evaluation

SimCLR linear evaluation was conducted across five random seeds.

| Metric | Result |
|---|---:|
| Mean test accuracy | 71.182% |
| Standard deviation | 1.360 pp |
| 95% confidence interval | 69.494%-72.870% |
| Mean macro F1 | 0.709804 |

### 7.3 Data-Efficiency Comparison

Mean test accuracy across five seeds:

| Labelled fraction | SimCLR | Supervised |
|---|---:|---:|
| 1% | 61.656% | 29.610% |
| 10% | 67.916% | 65.556% |
| 25% | 69.820% | 84.874% |
| 100% | 72.194% | 94.390% |

These results indicate that SimCLR performs better in the 1% labelled-data setting under the evaluated protocols.

At 25% and 100%, the supervised baseline achieves higher classification accuracy.

The methods use different training protocols: SimCLR pretraining uses unlabeled CIFAR-10 images, whereas supervised training uses labelled subsets. This distinction must be considered when interpreting the comparison.

### 7.4 Robustness Evaluation

The multi-seed robustness evaluation includes:

- Five random seeds.
- Two model approaches.
- Nineteen corruption types.
- Five severity levels.
- 960 recorded evaluation rows.

The evaluation results show that the supervised model maintains higher absolute accuracy across the tested corruption conditions, while SimCLR has a smaller average clean-to-corruption accuracy drop.

### 7.5 Statistical Analysis

The project includes paired statistical comparisons, confidence intervals and multiple-comparison corrections.

Both parametric and non-parametric analyses are used where appropriate.

The limited number of random seeds (five) is an important consideration when interpreting statistical significance and generalising findings.

### 7.6 Publication Figures

The robustness analysis includes six publication-oriented figure sets:

1. Clean versus corruption accuracy.
2. Severity-wise robustness.
3. Corruption-wise accuracy.
4. Five-seed variability.
5. Paired difference confidence intervals.
6. Accuracy drop comparison.

Both PNG and PDF figure outputs are available in the experiment results.

## 8. Reproducibility

To support reproducibility:

- Preserve the original experiment scripts.
- Record random seeds and configurations.
- Retain model checkpoints and result CSV files.
- Preserve shared data subsets.
- Report means and standard deviations across seeds.
- Document software and hardware environments.
- Keep training and evaluation protocols clearly separated.
- Report incomplete experiments transparently.
- Avoid changing experiment settings without documenting the change.

The `requirements.txt` file records the principal non-PyTorch Python dependencies.

Dataset files and model checkpoints are excluded from Git using `.gitignore`.

## 9. Research Limitations

The current research has several limitations:

- The evaluation primarily uses CIFAR-10 and CIFAR-10-C.
- Results do not establish generalisation to all datasets or real-world domains.
- SimCLR and supervised learning use different training protocols and data-access assumptions.
- Data-efficiency experiments use the full 50,000-image training pool, whereas linear evaluation uses a 45,000/5,000 training-validation split. Their training-image selections therefore overlap across experiments; this protocol difference should be considered when interpreting cross-experiment comparisons.
- Five random seeds provide limited statistical power.
- Mean corruption accuracy is not equivalent to official CIFAR-10-C mCE.
- Explainability results depend on the selected attribution method and faithfulness evaluation protocols.
- Grad-CAM visualisations and faithfulness metrics do not establish complete model interpretability.

These limitations should be considered in the research manuscript and any future extensions.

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

Run an individual experiment using its Python script.

For example:

```powershell
python .\32_multiseed_robustness_validation.py
```

Experiments may require considerable time, GPU memory and disk space. Check dataset paths, script configuration and checkpoint availability before execution.

**Important:** The robustness validation script initializes its output CSV at the beginning of a run. An interrupted run cannot automatically resume.

## 11. Repository and Data Availability

The source code, selected research outputs, documentation and dependency file are maintained in this GitHub repository:

https://github.com/Ganeshalingam-Abiram/self-supervised-visual-representation-research

Large dataset files and model checkpoints are not included in the public repository.

Users must obtain the datasets separately and reproduce the required local directory structure.

## 12. Current Research Status

The project contains implemented experiments, multi-seed evaluations, data-efficiency comparisons, robustness analyses, explainability evaluations, statistical outputs and publication figures.

The central research manuscript, consolidated documentation, final experimental review and publication preparation remain to be completed.

This repository documents the current implementation and should be updated as the research workflow, results and analysis evolve.

## 13. Author

Research project: **Evaluating Robust, Data-Efficient and Explainable Visual Representations through Self-Supervised Learning**

GitHub repository:
https://github.com/Ganeshalingam-Abiram/self-supervised-visual-representation-research
