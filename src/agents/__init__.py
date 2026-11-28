"""AGENT 5 - Correcteur : PROPOSE un plan, ne l'exécute jamais."""
from agents.llm import make_llm
from config import CAUSE_TO_ACTION
from schemas import PlanCorrection

PROMPT = """Tu proposes un plan de remédiation pour une anomalie de données déjà diagnostiquée.
Tu ne l'exécutes pas : un humain le validera. Action imposée : {action}.
Pour bad_price_unit : signaler les lignes suspectes d'abord, ne jamais écraser les prix.

Lot : {batch}
Diagnostic : {diagnosis}"""

_structured = None


def correcteur(state: dict) -> dict:
    global _structured
    if _structured is None:
        _structured = make_llm().with_structured_output(PlanCorrection)

    d = state["diagnosis"]
    action = CAUSE_TO_ACTION[d["root_cause"]]
    try:
        plan = _structured.invoke(PROMPT.format(action=action, batch=state["batch"], diagnosis=d))
    except Exception:
        plan = PlanCorrection(action=action, target=state["batch"],
                              steps=["Plan générique : à détailler par l'ingénieur"], risk="medium")
    plan.action = action                 # le LLM ne sort pas de la table d'actions autorisées
    plan.needs_human_approval = True
    return {"plan": plan.model_dump()}
