from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_minimal_parquet_artifact(
    folder: Path,
    *,
    n_rows: int = 10,
    include_timestamp_col: bool = True,
    parquet_name: str = "data.parquet",
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "lat_ret__GBP": [0.1 * i for i in range(n_rows)],
            "g_rng_mean": [1.0 + i for i in range(n_rows)],
        }
    )

    if include_timestamp_col:
        df["timestamp"] = pd.date_range("2020-01-01", periods=n_rows, freq="D", tz="UTC")
        df = df[["timestamp", "lat_ret__GBP", "g_rng_mean"]]

    out = folder / parquet_name
    df.to_parquet(out, index=False)
    return out
