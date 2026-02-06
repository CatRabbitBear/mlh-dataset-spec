from __future__ import annotations

from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field


class SplitOptions(BaseModel):
    """
    Generic options for split application.
    """

    model_config = ConfigDict(extra="allow")

    shuffle: bool = False  # for time series: default false


class TimeFractionSplitParams(BaseModel):
    """
    Fractions must sum to ~1.0 (we don't hard-enforce to avoid being annoying in v0.1.0).
    """

    train: float = 0.7
    val: float = 0.1
    test: float = 0.2


class TimeFractionSplitSpec(BaseModel):
    """
    Default split type for v0.1.0
    """

    model_config = ConfigDict(extra="allow")

    name: str = "default"
    kind: Literal["time_fraction"] = "time_fraction"

    index_col: str = "timestamp"

    params: TimeFractionSplitParams = Field(default_factory=TimeFractionSplitParams)
    options: SplitOptions = Field(default_factory=SplitOptions)


# Future: add TimeRangeSplitSpec, WalkForwardSplitSpec, PurgedKFoldSplitSpec, etc.
DatasetSplitSpec = Annotated[
    Union[TimeFractionSplitSpec],
    Field(discriminator="kind"),
]
