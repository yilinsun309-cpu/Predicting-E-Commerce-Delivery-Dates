"""Read archives written with different Parquet writer versions."""
import pandas as pd


def read_parquet(path):
    try:
        return pd.read_parquet(path)
    except OSError:
        # Some retained archives use page metadata unsupported by older PyArrow.
        import duckdb

        with duckdb.connect() as database:
            return database.read_parquet(str(path)).df()
