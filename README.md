# Confidence-Gated Feature Acquisition for Machine-Learning Phishing Detection

## Overview
This project evaluates machine-learning classifiers for phishing-website detection using the Web Page Phishing Detection dataset released by Hannousse and Yahiouche. The included code trains and evaluates:

- A Decision Tree classifier.
- A linear Support Vector Machine classifier.
- A reproduced Random Forest baseline implemented with scikit-learn.
- A heterogeneous stacked ensemble.
- A confidence-gated feature-acquisition cascade that uses URL, URL+content, and all-feature stages.

The Random Forest is a comparable scikit-learn reproduction of the benchmark idea rather than an exact reconstruction of every implementation detail from the original paper.

## Quick Start
Create and activate a virtual environment, then install the dependencies:

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the dataset from the official Mendeley Data page and place it at:

```text
data/raw/dataset_B_05_2020.csv
```

Run the full experiment pipeline:

```bash
python run_all.py
```

## Dataset
Dataset: Web Page Phishing Detection

Authors: Abdelhakim Hannousse and Salima Yahiouche

Repository: Mendeley Data

Version: 3

DOI: 10.17632/c2gw7fy2j4.3

Official page: https://data.mendeley.com/datasets/c2gw7fy2j4/3

Required file: dataset_B_05_2020.csv

The dataset is not included in this submission because of its size and must be downloaded separately. The code will stop with a helpful error if the dataset is missing.

## Project Structure

```text
cmpt479_assignment2_submission/
├── README.md
├── requirements.txt
├── .gitignore
├── run_all.py
├── src/
│   ├── config.py
│   ├── load_data.py
│   ├── preprocess.py
│   ├── feature_groups.py
│   ├── models.py
│   ├── cascade.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── feature_group_experiments.py
│   ├── plot_results.py
│   └── run_all.py
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
├── results/
│   └── .gitkeep
└── report/
    └── .gitkeep
```

Key files:

- run_all.py: Main pipeline entry point.
- src/config.py: Shared project paths and constants.
- src/load_data.py: Dataset loading and validation.
- src/preprocess.py: Train/test split generation.
- src/feature_groups.py: Feature-group definitions.
- src/models.py: Classifier factory definitions.
- src/cascade.py: Confidence-gated cascade implementation.
- src/train_models.py: Model training and model serialization.
- src/evaluate_models.py: Metric and confusion-matrix generation.
- src/feature_group_experiments.py: URL/content/external feature-group experiments.
- src/plot_results.py: Result plots.

## Running the Experiments
The complete workflow is run with:

```bash
python run_all.py
```

Individual stages can also be run directly:

```bash
python src/preprocess.py
python src/train_models.py
python src/evaluate_models.py
python src/feature_group_experiments.py
python src/plot_results.py
```

## Generated Outputs
Running the pipeline creates the following outputs under results/ and report/figures/:

- metrics.csv
- predictions.csv
- training_times.csv
- feature_group_metrics.csv
- cascade_threshold_search.csv
- cascade_threshold_selection.csv
- cascade_routing.csv
- cascade_stage_summary.csv
- confusion_matrices/
- feature_importance/
- models/
- figures/

These outputs are recreated as needed and are not shipped with the submission.

## Reproducibility Notes
The project uses:

- A fixed random seed of 42.
- A stratified train/test split.
- Internal validation logic for cascade threshold selection.
- The same source code paths in the submission folder as the original project.
