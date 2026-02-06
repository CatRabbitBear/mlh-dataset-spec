from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from .schema import DatasetSchema


class DatasetManifest(BaseModel):
    """
    Mirrors your manifest.json closely.

    Notes:
    - `schema` here is optional, and when present it can validate as DatasetSchema.
    - `spec` and `extras` are intentionally free-form dictionaries.
    """

    model_config = ConfigDict(extra="allow")

    created_at: datetime
    dataset_name: str

    # you currently store date_range as ["...", "..."] strings
    date_range: Optional[List[str]] = None

    extras: Dict[str, Any] = Field(default_factory=dict)
    row_count: Optional[int] = None

    schema: Optional[DatasetSchema] = None

    # your manifest.spec is already a dict with timeframe/universe/etc
    spec: Dict[str, Any] = Field(default_factory=dict)

    version: Optional[str] = None
