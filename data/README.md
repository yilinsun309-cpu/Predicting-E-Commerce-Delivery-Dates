# Olist data provenance

The nine CSV files are the Brazilian E-Commerce Public Dataset published by Olist on Kaggle. They were downloaded from the GitHub mirror and decompressed. The Parquet files under the project source directory are derived by selecting, aggregating and splitting the records for the delivery-date study.

- [Olist original dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- [CSV mirror and attribution](https://github.com/infobarbosa/dataset-olist)
- [Data license: CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)


## Layout

- `raw/`: the nine original CSVs, stored once.
- `processed/`: derived train, validation, and test Parquet files.
- `metadata/`: the feature definitions for those derived files.
- `validation_archive/`: preserved candidate forecasts for validation replay and presentation-era comparison.

Regenerate derived splits with `python -m src.run_project prepare` from the project root. These data directories retain the source dataset's attribution; they do not establish a new license for the project code or report.
