from typing import Literal, Optional
from pydantic import BaseModel, Field

from config import ROOT_CAUSES


class Evidence(BaseModel):
    metric: str
    value: float
    reference: Optional[float]   # null si pas de référence (ex. data_age_days)


class Diagnosis(BaseModel):   # identique à ton schéma actuel
    root_cause: Literal[tuple(ROOT_CAUSES)]  # type: ignore
    symptoms: list[str] = Field(description="alertes qui sont des conséquences, pas la cause")
    evidence: list[Evidence]
    explanation: str
    confidence: float = Field(ge=0, le=1)
    proposed_action: Literal["rerun_previous_batch", "quarantine_batch", "fix_upstream", "escalate"]


class PlanCorrection(BaseModel):
    action: Literal["rename_column", "deduplicate", "flag_and_rescale_prices", "reingest_data",
                    "rebalance_sample", "impute_nulls", "no_action"]
    target: str = Field(description="colonne / table / lot visé")
    steps: list[str]
    risk: Literal["low", "medium", "high"]
    needs_human_approval: bool = True


class Verification(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)
