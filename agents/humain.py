from langgraph.types import interrupt


def humain(state: dict) -> dict:
    decision = interrupt({
        "batch": state["batch"],
        "diagnosis": state["diagnosis"],
        "plan": state["plan"],
        "question": "Approuver ce plan ? Répondre {'approved': true/false, 'comment': '...'}",
    })
    return {"human_decision": decision}