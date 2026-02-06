from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from mlh_data.models.manifest import DatasetManifest
from mlh_data.models.roles import DatasetRoles
from mlh_data.models.schema import DatasetSchema
from mlh_data.models.splits import DatasetSplitSpec, TimeFractionSplitSpec
from mlh_data.models.stats import DatasetStats

from .json_files import (
    load_manifest,
    load_roles,
    load_schema,
    load_split_specs,
    load_stats,
)


class DatasetArtifactError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedArtifact:
    """
    A loaded dataset artifact folder (data + optional metadata).
    """

    path: Path
    data_path: Path

    # Data loaded from parquet (current v0.1.0 behaviour)
    df: pd.DataFrame

    # Optional metadata
    manifest: Optional[DatasetManifest]
    schema: Optional[DatasetSchema]
    roles: Optional[DatasetRoles]
    stats: Optional[DatasetStats]
    split_specs: Dict[str, DatasetSplitSpec]

    # Diagnostics
    warnings: List[str]
    defaults_used: Dict[str, Any]

    # Resolved key columns
    index_col: str


def resolve_artifact_path(
    registry_root: Path,
    dataset_folder_name: str,
    version: str,
    *,
    datasets_dir_name: str = "datasets",
) -> Path:
    """
    Helper for your registry layout:
      fx-registry/datasets/<dataset_folder_name>/<version>/
    """
    return registry_root / datasets_dir_name / dataset_folder_name / version


def _infer_index_col_from_df(df: pd.DataFrame) -> Optional[str]:
    """
    Try to infer a plausible time/index column.
    """
    candidates = ("timestamp", "time", "date", "datetime", "dt")
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def _resolve_index_col(
    df: pd.DataFrame,
    roles: Optional[DatasetRoles],
    schema: Optional[DatasetSchema],
    warnings: List[str],
) -> str:
    """
    Determine ordering key for time series splits.
    Priority:
      1) roles.index_col
      2) schema.index[0]
      3) infer from df columns
    Raise if still unknown (finance leakage risk).
    """
    if roles and roles.index_col:
        return roles.index_col

    if schema and schema.index_col:
        warnings.append(
            "Dataset artifact metadata: roles.json missing; using schema.index[0] as index_col"
        )
        return schema.index_col

    inferred = _infer_index_col_from_df(df)
    if inferred is not None:
        warnings.append(
            f"Dataset artifact metadata: missing roles/schema index; inferred index_col='{inferred}'"
        )
        return inferred

    raise DatasetArtifactError(
        "Unable to determine index/order column. Provide roles.json (index_col) "
        "or schema.json (index[0]) or include a recognizable time column."
    )


def _default_split_spec(index_col: str) -> TimeFractionSplitSpec:
    """
    Fallback split spec when none are provided in splits/.
    """
    return TimeFractionSplitSpec(
        name="default",
        kind="time_fraction",
        index_col=index_col,
        # defaults are 70/10/20 with shuffle False
    )


def _apply_time_fraction_split(
    df: pd.DataFrame,
    index_col: str,
    spec: TimeFractionSplitSpec,
) -> Dict[str, pd.DataFrame]:
    """
    Applies a deterministic time-ordered fraction split.
    Returns dict with keys: train/val/test.
    """
    if index_col not in df.columns:
        # Allow timestamp to be the index as well
        if df.index.name == index_col:
            ordered = df.sort_index()
        else:
            raise DatasetArtifactError(
                f"Index col '{index_col}' not found in dataframe columns and is not the dataframe index."
            )
    else:
        ordered = df.sort_values(index_col)

    n = len(ordered)
    if n == 0:
        return {"train": ordered.copy(), "val": ordered.copy(), "test": ordered.copy()}

    p = spec.params
    train_n = int(n * p.train)
    val_n = int(n * p.val)

    # Ensure we don't exceed n
    train_end = max(0, min(n, train_n))
    val_end = max(train_end, min(n, train_end + val_n))

    train = ordered.iloc[:train_end]
    val = ordered.iloc[train_end:val_end]
    test = ordered.iloc[val_end:]

    return {"train": train, "val": val, "test": test}


def load_artifact(
    artifact_path: Path,
    *,
    parquet_filename: str = "data.parquet",
    load_dataframe: bool = True,
) -> LoadedArtifact:
    """
    Load an artifact folder.

    Hard requirements:
      - data.parquet exists (and is readable if load_dataframe=True)
      - an index/order column can be determined

    Soft requirements:
      - all metadata files are optional; missing/invalid => warnings

    Returns LoadedArtifact (df + metadata + warnings + defaults).
    """
    warnings: List[str] = []
    defaults_used: Dict[str, Any] = {}

    artifact_path = Path(artifact_path)
    data_path = artifact_path / parquet_filename

    if not data_path.exists():
        raise DatasetArtifactError(f"Missing required parquet file: {data_path}")

    if not data_path.is_file():
        raise DatasetArtifactError(f"Expected parquet path to be a file, got: {data_path}")

    # Load metadata (soft)
    manifest, warnings = load_manifest(artifact_path, warnings)
    schema, warnings = load_schema(artifact_path, warnings)
    roles, warnings = load_roles(artifact_path, warnings)
    stats, warnings = load_stats(artifact_path, warnings)
    split_specs, warnings = load_split_specs(artifact_path, warnings)

    # Load dataframe (hard if requested)
    if load_dataframe:
        try:
            df = pd.read_parquet(data_path)
        except Exception as e:  # noqa: BLE001
            raise DatasetArtifactError(
                f"Failed to read parquet file {data_path}: {type(e).__name__}: {e}"
            ) from e
    else:
        # Still return a placeholder; caller can read later
        df = pd.DataFrame()

    # Determine index/order column (hard)
    index_col = _resolve_index_col(df, roles, schema, warnings)

    # If no split specs found, inject default
    if not split_specs:
        warnings.append(
            "Dataset artifact metadata: no split specs; using default 70/10/20 time_fraction split"
        )
        default = _default_split_spec(index_col)
        split_specs = {default.name: default}
        defaults_used["split_spec"] = "default_time_fraction_70_10_20"

    # If roles missing, default to "all non-index columns are features"
    if roles is None:
        inferred_features = [c for c in df.columns if c != index_col]
        roles = DatasetRoles(
            index_col=index_col,
            feature_cols=inferred_features,
            target_cols=[],
            group_cols=[],
            ignore_cols=[],
        )
        warnings.append(
            "Dataset artifact metadata: roles.json missing; inferred feature_cols as all non-index columns"
        )
        defaults_used["roles"] = "inferred_features_all_non_index"

    # If schema missing, infer minimal schema
    if schema is None:
        inferred_dtypes = {c: str(df[c].dtype) for c in df.columns}
        schema = DatasetSchema(
            columns=list(df.columns),
            dtypes=inferred_dtypes,
            index=[index_col],
            feature_meta={},
            warnings=["Inferred schema from parquet (schema.json missing)."],
        )
        warnings.append(
            "Dataset artifact metadata: schema.json missing; inferred schema from parquet"
        )
        defaults_used["schema"] = "inferred_from_parquet"

    return LoadedArtifact(
        path=artifact_path,
        data_path=data_path,
        df=df,
        manifest=manifest,
        schema=schema,
        roles=roles,
        stats=stats,
        split_specs=split_specs,
        warnings=warnings,
        defaults_used=defaults_used,
        index_col=index_col,
    )


def get_split_frames(
    loaded: LoadedArtifact,
    *,
    split_name: str = "default",
) -> Dict[str, pd.DataFrame]:
    """
    Convenience helper: apply a split spec to produce train/val/test frames.

    Currently supports:
      - kind == "time_fraction"
    """
    if split_name not in loaded.split_specs:
        raise DatasetArtifactError(
            f"Split spec '{split_name}' not found. Available: {sorted(loaded.split_specs.keys())}"
        )

    spec = loaded.split_specs[split_name]

    # Discriminated union: in v0.1.0 only TimeFractionSplitSpec exists
    if isinstance(spec, TimeFractionSplitSpec):
        return _apply_time_fraction_split(loaded.df, loaded.index_col, spec)

    raise DatasetArtifactError(f"Unsupported split kind: {getattr(spec, 'kind', 'unknown')}")
