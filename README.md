# Predicting E-Commerce Delivery Dates

## An Olist Case Study

Predicting when an e-commerce order will arrive using information available at checkout. This project compares historical baselines, classification models, logistics-profile trees, and an ensemble of LightGBM, random forest, and a neural network on the Olist dataset.

This is the anonymized public edition of a team data mining project.

- [Read the final report](reports/Final_Report.pdf).
- [Open the complete executed analysis](notebooks/Final_Submission.ipynb).
- [Inspect the archived evaluation metrics](results/01_model_performance/historical_backtest_metrics.csv) and [figures](results/02_figures/).
- [中文结果索引](results/README.md)
- [Follow the work log](WORK_LOG.md).

## Findings

On the recorded historical backtest of 14,431 delivered orders, mean absolute error was **11.33 days** for Olist's recorded estimate and **3.57 days** for the selected three-model ensemble. Cluster-specific trees scored **3.97 days**, compared with **3.72 days** for the selected global tree. These are archived study results; the notebook and report describe the temporal splits, validation choices, and limitations. The backtest had been examined during development and is not an independent prospective evaluation.

![Historical backtest comparison](results/02_figures/historical_backtest_mae.png)

## Repository layout

```text
notebooks/       Complete analysis notebook
src/             Preprocessing, classification, clustering, prediction, evaluation, shared utilities
data/            One raw CSV set, derived splits, and validation archives
results/         Final study results, figures, and supporting experiment records
reports/         Anonymized final report
references/      Dataset and research sources
```

The notebook is the complete report workflow, including association analysis and supplementary experiments. The modular scripts provide the original component experiments through one command-line entry point. Published results are retained in `results/`; new script runs default to `results/runs/`.

## Reproduce the notebook

The submitted notebook records Python 3.13.5 and the dependency versions in [requirements.txt](requirements.txt) and [run_environment.json](results/05_reproducibility/notebook_run_environment.json). From the project root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps mlxtend==0.25.0
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `notebooks/Final_Submission.ipynb`, select the environment's kernel, and choose **Restart Kernel and Run All Cells**. It finds `data/raw/`, rebuilds features, fits the retained model recipes, and writes results to `results/`. It also replays the wider candidate selection from archived validation predictions. A full run includes expensive model grids and a full-training silhouette calculation.

Saved notebook outputs and report results come from the original submission. Repository preparation checked relocated paths, imports, preprocessing, and archived scores; it did not rerun all model training. The local checking environment and exact checks are recorded in [repository_checks.json](results/05_reproducibility/repository_organization_checks.json).

## Run the component scripts

Use Python from the installed environment. Run these commands from the project root:

```powershell
python -m src.run_project prepare
python -m src.run_project classify
python -m src.run_project cluster
python -m src.run_project routing
python -m src.run_project final
```

Run `cluster` before `routing`. The `final` command requires a new prediction output directory; for another experiment, pass `--results results/runs/experiment-02`. Model settings and archived reference predictions are loaded from this repository.

Check the saved ensemble scores without retraining:

```powershell
python -m src.run_project evaluate
```

Replay all 274,428 archived validation weight candidates, if needed:

```powershell
python -m src.run_project weights
```

## Data, sources, and attribution

The nine raw CSVs are kept once in `data/raw/`. See [data provenance and license](data/README.md) and [research references](references/README.md).

This edition starts with a separate import of the anonymized project. The report retains the original analysis and findings.

## Keep a work record

Update [WORK_LOG.md](WORK_LOG.md) when completing a meaningful change, then commit the relevant files with a specific description. The GitHub commit history records each subsequent saved change.

```powershell
git status
git diff
git add -- WORK_LOG.md path/to/changed-file
git diff --cached
git commit -m "docs: explain the validation workflow"
git push
```
