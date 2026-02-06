from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class FeatureMeta(BaseModel):
    """
    Free-form per-feature metadata. We keep this permissive to match your current output
    and future-proof for other datasets.
    """

    model_config = ConfigDict(extra="allow")


class DatasetSchema(BaseModel):
    """
    Matches your current schema.json (and the `manifest.schema` structure you embed).
    """

    model_config = ConfigDict(extra="allow")

    columns: List[str] = Field(default_factory=list)
    dtypes: Dict[str, str] = Field(default_factory=dict)

    # e.g. ["timestamp"] in your output
    index: List[str] = Field(default_factory=list)

    # per column -> metadata dict
    feature_meta: Dict[str, FeatureMeta] = Field(default_factory=dict)

    # any warnings produced at build time
    warnings: List[str] = Field(default_factory=list)

    @property
    def index_col(self) -> Optional[str]:
        return self.index[0] if self.index else None
