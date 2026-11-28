"""AGENT 3 - Diagnostiqueur : le LLM explique, Pydantic valide."""
from agents.llm import make_llm
from schemas import Diagnosis

PROMPT = """Tu es un ingénieur DataOps. Des contrôles qualité ont levé des alertes sur un lot.
Identifie LA cause racine, classe les autres alertes comme symptômes si elles en découlent,
et cite uniquement des valeurs présentes dans les preuves (champ metric = nom exact de la métrique).
Si les preuves ne suffisent pas, root_cause="unknown".

Règle : une alerte marquée role="symptom_candidate" ne peut pas être la cause racine
si l'alerte qui la cause est présente. Désigne alors l'autre alerte comme cause.

Alertes : {findings}
Preuves : {evidence}"""

_structured = None


def diagnostiqueur(state: dict) -> dict:
    global _structured
    if _structured is None:
        _structured = make_llm().with_structured_output(Diagnosis)

    prompt = PROMPT.format(findings=state["findings"], evidence=state["evidence"])
    v = state.get("verification")
    if v and not v["ok"]:
        prompt += "\n\nTa réponse précédente a été rejetée par le vérificateur :\n- " + "\n- ".join(v["errors"])
        prompt += "\nCorrige uniquement ces points."
    d = _structured.invoke(prompt)
    return {"diagnosis": d.model_dump(), "retries": state.get("retries", 0) + 1}
