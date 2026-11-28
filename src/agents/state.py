from typing import TypedDict, Optional

class State(TypedDict):
    lot: str
    alertes: list
    preuves: dict
    diagnostic: Optional[dict]
    verification: Optional[dict]
    plan_correction: Optional[dict]