from typing import TypedDict, Optional


class State(TypedDict, total=False):
    batch: str
    metrics: dict
    reference: dict
    findings: list
    evidence: dict
    diagnosis: Optional[dict]
    verification: Optional[dict]
    retries: int
    plan: Optional[dict]
    human_decision: Optional[dict]