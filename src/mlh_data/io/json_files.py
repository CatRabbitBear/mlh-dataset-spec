from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError

from mlh_data.models.manifest import DatasetManifest
from mlh_data.models.schema import DatasetSchema
from mlh_data.models.roles import DatasetRoles
from mlh_data.models.splits import DatasetSplitSpec
from mlh_data.models.stats import DatasetStats

T = TypeVar("T", bound=BaseModel)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _try_load_model(
    model_type: Type[T],
    path: Path,
    warnings: List[str],
    *,
    warn_on_missing: bool = True,
    warn_prefix: str = "Dataset artifact metadata",
) -> Optional[T]:
    """
    Attempt to load and validate a JSON file into a Pydantic model.
    - Missing file => None (+ warning by default)
    - Validation error => None (+ warning)
    - JSON parse error / IO error => None (+ warning)
    """
    if not path.exists():
        if warn_on_missing:
            warnings.append(f"{warn_prefix}: missing {path.name}")
        return None

    try:
        raw = _read_json(path)
    except Exception as e:  # noqa: BLE001 - keep broad; this is a soft loader
        warnings.append(f"{warn_prefix}: failed to read {path.name}: {type(e).__name__}: {e}")
        return None

    try:
        # pydantic v2: model_validate
        return model_type.model_validate(raw)
    except ValidationError as e:
        warnings.append(f"{warn_prefix}: invalid {path.name}: {e.__class__.__name__}: {e}")
        return None
    except Exception as e:  # noqa: BLE001
        warnings.append(f"{warn_prefix}: failed to parse {path.name}: {type(e).__name__}: {e}")
        return None


def load_manifest(
    folder: Path, warnings: Optional[List[str]] = None
) -> Tuple[Optional[DatasetManifest], List[str]]:
    warnings = warnings or []
    return _try_load_model(DatasetManifest, folder / "manifest.json", warnings), warnings


def load_schema(
    folder: Path, warnings: Optional[List[str]] = None
) -> Tuple[Optional[DatasetSchema], List[str]]:
    warnings = warnings or []
    return _try_load_model(DatasetSchema, folder / "schema.json", warnings), warnings


def load_roles(
    folder: Path, warnings: Optional[List[str]] = None
) -> Tuple[Optional[DatasetRoles], List[str]]:
    warnings = warnings or []
    return _try_load_model(DatasetRoles, folder / "roles.json", warnings), warnings


def load_stats(
    folder: Path, warnings: Optional[List[str]] = None
) -> Tuple[Optional[DatasetStats], List[str]]:
    warnings = warnings or []
    return _try_load_model(DatasetStats, folder / "stats.json", warnings), warnings


def load_split_specs(
    folder: Path,
    warnings: Optional[List[str]] = None,
) -> Tuple[Dict[str, DatasetSplitSpec], List[str]]:
    """
    Loads all split specs from folder/splits/*.json into a dict keyed by spec.name.
    Missing splits folder => empty dict (+ warning).
    Invalid files => skipped (+ warnings).
    """
    warnings = warnings or []
    splits_dir = folder / "splits"
    specs: Dict[str, DatasetSplitSpec] = {}

    if not splits_dir.exists():
        warnings.append("Dataset artifact metadata: missing splits/ directory")
        return specs, warnings

    if not splits_dir.is_dir():
        warnings.append("Dataset artifact metadata: splits exists but is not a directory")
        return specs, warnings

    for p in sorted(splits_dir.glob("*.json")):
        spec = _try_load_model(
            DatasetSplitSpec, p, warnings, warn_on_missing=False, warn_prefix="Split spec"
        )
        if spec is None:
            continue

        # Key by spec.name; if missing/empty, fall back to filename stem
        name = getattr(spec, "name", None) or p.stem
        if name in specs:
            warnings.append(
                f"Split spec: duplicate name '{name}' (file {p.name}); overwriting previous"
            )
        specs[name] = spec

    if not specs:
        warnings.append(
            "Dataset artifact metadata: no split specs found in splits/ (expected at least default.json)"
        )

    return specs, warnings
