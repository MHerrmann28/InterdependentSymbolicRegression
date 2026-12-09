from typing import Annotated, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
PointMatrix = Annotated[
    List[List[FiniteFloat]],
    Field(description="Shape [2, N]: row 0 = inputs, row 1 = outputs"),
]


class Solution(BaseModel):
    f: str = Field(description="Independent expression f(x)")
    g: str = Field(description="Dependent expression g(x, f(x))")
    nrmse: float


class FitResponse(BaseModel):
    combined: Optional[Solution] = None
    mcts: Optional[Solution] = None
    rollout: Optional[Solution] = None


class FitRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # unknown fields -> 422 instead of being silently ignored
        json_schema_extra={
            "example": {
                "points_ind": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
                "points_dep": [[0.5, 1.0, 1.5], [1.6, 3.3, 4.9]],
            }
        },
    )

    points_ind: PointMatrix  # x  and f(x)
    points_dep: PointMatrix  # x' and g(x', f(x'))

    @model_validator(mode="after")
    def _check_shape(self) -> "FitRequest":
        for name in ("points_ind", "points_dep"):
            p = getattr(self, name)
            if len(p) != 2 or len(p[0]) == 0 or len(p[0]) != len(p[1]):
                raise ValueError(f"{name} must have shape [2, N] with N > 0")
        return self
