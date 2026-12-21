# 90-Day Repeat Purchase Prediction – Group 25

Machine Learning project 2026/27, NOVA IMS. The goal is to predict whether a customer of a distributor will buy again within 90 days of a purchase, so that retention efforts go to the customers least likely to return.

The main deliverable is [`notebooks/Notebook_Group25_final.ipynb`](notebooks/Notebook_Group25_final.ipynb).

**Group members:** Eduardo Duarte, Sergio Vidal-Quadras and Denmark Musica.

## What the notebook does

1. **Explores the data:** 6,534 labelled purchases from 610 customers, a customer table, and 986 later purchases to predict.
2. **Cleans and prepares it:** sets impossible values to missing, rebuilds 727 missing values from mathematical relationships between columns, and adds behavioural and regional features.
3. **Validates in time order:** the newest 20% of dated purchases are a holdout, and model choices use five expanding folds. A 90-day purge before each validation period prevents overlapping target windows.
4. **Selects features:** a 3-of-4 vote (statistical relevance, Lasso, RFE and Random Forest importance) is fitted only on the training data of each split.
5. **Compares and tunes models:** Logistic Regression, Decision Tree, KNN, Random Forest and Gradient Boosting, each with its own decision threshold, plus 108 soft-voting ensembles.
6. **Analyses the final model:** holdout evaluation, ablation study, error analysis and usefulness for retention.
7. **Creates the Kaggle submission:** refits the final model on all 6,469 dated purchases and predicts the test set.

## Results

The final model is a **Random Forest** with 750 trees, a maximum depth of 24, at least 10 purchases per leaf and a decision threshold of 0.43. The final fit keeps 18 of the 47 candidate features.

| | F1 | ROC-AUC | F1 of always predicting "repeat" |
|---|---:|---:|---:|
| Cross-validation (out-of-fold) | 0.752 | 0.783 | 0.712 |
| Holdout | 0.803 | 0.813 | 0.753 |

- **Usefulness for retention:** the 30% of holdout purchases with the lowest predicted probability contain 54% of all non-repeat cases.
- **Main limitation:** the model finds only about half of the non-repeat cases (52% on the holdout). It mostly misses customers with a long purchase history who stop buying.
- **Ensembles:** the best one scored 0.756 out-of-fold, but needs five models. We kept the single Random Forest because it is simpler.

## Set up the environment

### 1. Install Conda

Install [Miniconda or Anaconda](https://www.anaconda.com/download). Use Anaconda Prompt on Windows, or a terminal on macOS and Linux, and check that it works:

```text
conda --version
```

### 2. Get the repository

```text
git clone https://github.com/sergiovqc1/machine_learning_202627.git
cd machine_learning_202627
```

### 3. Create and activate the environment

```text
conda env create -f environment.yml
conda activate machine_learning_project
```

This installs Python 3.12 and the package versions used in the notebook.

### 4. Run the notebook

```text
jupyter notebook notebooks/Notebook_Group25_final.ipynb
```

Select **Run > Run All Cells**.

- **Folder structure:** keep it unchanged, because the notebook reads and writes files by relative path.
- **Hyperparameter searches:** these are slow, so their saved results are loaded from `results/tuning_f1/`. A search only runs again if its `.csv` file there is missing. Delete that file to repeat it.
- **Submission files:** the notebook overwrites `submissions/Submission.csv`. It never overwrites the numbered Kaggle file (`ML_Group_25_Version12.csv`), and stops with an error if the new predictions differ from it.
- **Small differences between computers:** tree-based models can score slightly differently on Windows and macOS, even with the same package versions. The notebook checks its results against the saved searches and accepts small differences.

## Repository structure

```text
data/               Train, test, customer table and sample submission
notebooks/          Final notebook, and an earlier version (Notebook_Group25_updated.ipynb)
results/tuning_f1/  Saved hyperparameter search results used by the final notebook
submissions/        Submission.csv (final model), numbered Kaggle files, model_*.csv, experimental/ and tuned/
environment.yml     Conda environment
```

## Common problems

| Problem | Solution |
|---|---|
| `conda` is not recognised on Windows | Use Anaconda Prompt, or run `conda init powershell` once and reopen PowerShell. |
| `EnvironmentFileNotFound` | Change into the folder that contains `environment.yml`. |
| The environment already exists | Close Jupyter and VS Code, run `conda env remove -n machine_learning_project`, then create it again (step 3). |
| Imports fail in Jupyter | Stop Jupyter, activate `machine_learning_project` and start Jupyter again. |
| A data file is not found | Check that the notebook is still in `notebooks/` and the data in `data/`. |
| `ML_Group_25_Version12.csv already exists with different predictions` | The model or data changed, or the notebook ran on a different type of computer. Increase `KAGGLE_VERSION` in Section 5.3 to save a new file. |
