from __future__ import annotations

import pytest

from mlh_data.io.artifact_loader import DatasetArtifactError, load_artifact


def test_load_artifact_raises_if_parquet_missing(artifact_dir) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(DatasetArtifactError) as e:
        load_artifact(artifact_dir)

    assert "Missing required parquet file" in str(e.value)
