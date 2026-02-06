from __future__ import annotations

from typing import List
from pydantic import BaseModel, ConfigDict, Field


class DatasetRoles(BaseModel):
    """
    Defines the *meaning* of columns (features/targets/index), separate from schema.
    This is new compared to your current outputs.
    """

    model_config = ConfigDict(extra="allow")

    index_col: str = "timestamp"

    feature_cols: List[str] = Field(default_factory=list)
    target_cols: List[str] = Field(default_factory=list)

    # Useful for panel/asset datasets later
    group_cols: List[str] = Field(default_factory=list)

    # Columns to ignore for modelling (ids, text, etc)
    ignore_cols: List[str] = Field(default_factory=list)
