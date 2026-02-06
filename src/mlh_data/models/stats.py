from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, ConfigDict


class DatasetStats(BaseModel):
    """
    stats.json is diagnostics. Keep permissive; you already have rich content here.
    """

    model_config = ConfigDict(extra="allow")

    # A couple common fields you already emit; everything else can live in extra fields.
    feature_count: Optional[int] = None
    rows: Optional[int] = None
