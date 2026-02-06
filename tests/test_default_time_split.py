from __future__ import annotations

import pytest
from helpers import write_minimal_parquet_artifact

from mlh_data.io.artifact_loader import DatasetArtifactError, get_split_frames, load_artifact


def test_default_time_fraction_split_is_70_10_20(artifact_dir) -> None:
    # Only write parquet; omit roles/splits so loader uses fallbacks
    write_minimal_parquet_artifact(artifact_dir, n_rows=10, include_timestamp_col=True)

    loaded = load_artifact(artifact_dir)
    splits = get_split_frames(loaded, split_name="default")

    assert set(splits.keys()) == {"train", "val", "test"}
    assert len(splits["train"]) == 7
    assert len(splits["val"]) == 1
    assert len(splits["test"]) == 2

    # Ensure time ordering is preserved in each split
    assert splits["train"]["timestamp"].is_monotonic_increasing
    assert splits["val"]["timestamp"].is_monotonic_increasing
    assert splits["test"]["timestamp"].is_monotonic_increasing

    # Loader should warn that it inferred roles and injected default split spec
    assert any("no split specs" in w.lower() for w in loaded.warnings)
    assert any("roles.json missing" in w.lower() for w in loaded.warnings)


def test_raises_if_no_index_col_can_be_determined(artifact_dir) -> None:
    # parquet exists but doesn't contain timestamp column and no metadata
    write_minimal_parquet_artifact(artifact_dir, n_rows=10, include_timestamp_col=False)

    with pytest.raises(DatasetArtifactError) as e:
        load_artifact(artifact_dir)

    assert "Unable to determine index/order column" in str(e.value)
