# Results

The CSV, JSON, Parquet, and figure files at this level are the archived final notebook results. `run_environment.json` and `submission_checks.json` describe that original run.

`experiments/` contains supporting records for preprocessing, classification, clustering, and ensemble prediction. These preserve the component scripts' original outputs and selection records. The final notebook is the reference for the complete report comparisons.

`repository_checks.json` records checks performed after reorganizing the repository; it is separate from the original experiment audits. New command-line experiment outputs go to `runs/` by default. The full notebook writes to the top-level results, so inspect the Git diff after rerunning it.
