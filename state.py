from typing import TypedDict, Optional


class State(TypedDict, total=False):
    batch: str                     # alias opaque (b_xxxxxx)
    metrics: dict
    reference: dict
    findings: list                 # [{"check","metric","value","ref","role"}]
    evidence: dict
    diagnosis: Optional[dict]
    verification: Optional[dict]
    retries: int
    plan: Optional[dict]
    human_decision: Optional[dict]
    generated_test: Optional[dict]
