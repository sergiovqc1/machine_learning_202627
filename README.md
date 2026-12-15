# 90-Day Repeat Purchase Prediction – Group 25

Machine Learning project 2026/27, NOVA IMS. The goal is to predict whether a customer of a distributor will buy again within 90 days of a purchase, so that retention efforts go to the customers least likely to return.

The main deliverable is [`notebooks/Notebook_Group25_updated.ipynb`](notebooks/Notebook_Group25_updated.ipynb).

## What the notebook does

1. **Explores the data:** 6,534 labelled purchases from 610 customers, a customer table, and 986 later purchases to predict.
2. **Cleans and prepares it:** sets impossible values to missing, rebuilds 727 missing values from exact relationships between columns, and adds behaviour and regional features.
3. **Validates in time order:** the newest 20% of purchases are a holdout, and model choices use five expanding folds. Training rows from the 90 days before each validation period are removed, because each label looks 90 days ahead.
4. **Selects features:** a 3-of-4 vote (relevance, Lasso, RFE, Random Forest importance) runs inside every model pipeline, on its training data only.
5. **Compares and tunes models:** Logistic Regression, KNN, Decision Tree, Random Forest and Gradient Boosting, each with its own decision threshold, plus 108 soft-voting ensembles.
6. **Analyses the final model:** ablation study, error analysis and usefulness for retention.
7. **Creates the Kaggle submission files.**

### Results

The final model is a regularised Gradient Boosting classifier with a decision threshold of 0.47.

| | F1 | ROC-AUC | F1 of always predicting "repeat" |
|---|---:|---:|---:|
| Cross-validation (out-of-fold) | 0.749 | 0.778 | 0.712 |
| Holdout | 0.790 | 0.814 | 0.753 |

The 30% of holdout purchases with the lowest predicted probability contain 55% of all non-returners.

## Set up the environment

### 1. Install Conda

Install [Miniconda or Anaconda](https://www.anaconda.com/download), then check that it works. On Windows, use Anaconda Prompt.

```text
conda --version
```

### 2. Get the repository

```text
git clone -b eduardo_main_changes_for_submission https://github.com/EduardoFDuarte/machine_learning_202627.git
cd machine_learning_202627
```

### 3. Create and activate the environment

**Windows:**

```text
conda env create -f environment.yml
conda activate machine_learning_project
```

**macOS or Linux:** `environment.yml` contains Windows-only packages, so install the main packages directly, with the same versions:

```text
conda create -n machine_learning_project -c conda-forge python=3.13 pip
conda activate machine_learning_project
pip install numpy==2.4.6 pandas==2.3.3 scipy==1.18.0 scikit-learn==1.9.0 matplotlib==3.11.0 seaborn==0.13.2 jinja2==3.1.6 joblib==1.5.3 ipykernel==6.30.1 notebook==7.4.5
```

### 4. Run the notebook

```text
jupyter notebook notebooks/Notebook_Group25_updated.ipynb
```

Select **Run > Run All Cells**. A full run took about 7 minutes on our computer.

- Keep the folder structure unchanged: the notebook reads and writes files by relative path.
- Running it overwrites the files in `submissions/`.
- The hyperparameter searches are commented out and their saved results are loaded from `results/tuning_f1/`. To repeat a search, uncomment its `run_search(...)` line. This takes much longer and overwrites the saved results.

## Repository structure

```text
data/               Train, test, customer table and sample submission
notebooks/          Main notebook, and the earlier Random Forest notebook
results/tuning_f1/  Saved hyperparameter search results used by the notebook
submissions/        submission.csv (final model) and one file per tuned model
docs/               Defence guide and supporting documents
environment.yml     Conda environment (Windows)
```

[`docs/Defence_Guide_Group25_updated.docx`](docs/Defence_Guide_Group25_updated.docx) explains the theory and the decisions behind each step.

## Common problems

| Problem | Solution |
|---|---|
| `conda` is not recognised on Windows | Use Anaconda Prompt, or run `conda init powershell` once and reopen PowerShell. |
| `EnvironmentFileNotFound` | Change into the folder that contains `environment.yml`. |
| The environment already exists | Run `conda env update -f environment.yml --prune`. |
| Imports fail in Jupyter | Stop Jupyter, activate `machine_learning_project` and start Jupyter again. |
| A data file is not found | Check that the notebook is still in `notebooks/` and the data in `data/`. |
