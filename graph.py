from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import State
from config import MAX_RETRIES
from agents.detecteur import detecteur
from agents.investigateur import investigateur
from agents.diagnostiqueur import diagnostiqueur
from agents.verificateur import verificateur
from agents.correcteur import correcteur
from agents.humain import humain
from agents.testeur import testeur


def after_detecteur(s):
    return "investigateur" if s["findings"] else END


def after_verificateur(s):
    if s["verification"]["ok"]:
        return "correcteur"
    return "diagnostiqueur" if s["retries"] < MAX_RETRIES else END


def after_humain(s):
    # le test n'est écrit qu'après approbation humaine
    return "testeur" if (s.get("human_decision") or {}).get("approved") else END


def build_app(checkpointer=None):
    g = StateGraph(State)
    for name, fn in [("detecteur", detecteur), ("investigateur", investigateur),
                     ("diagnostiqueur", diagnostiqueur), ("verificateur", verificateur),
                     ("correcteur", correcteur), ("humain", humain),
                     ("testeur", testeur)]:
        g.add_node(name, fn)
    g.set_entry_point("detecteur")
    g.add_conditional_edges("detecteur", after_detecteur)
    g.add_edge("investigateur", "diagnostiqueur")
    g.add_edge("diagnostiqueur", "verificateur")
    g.add_conditional_edges("verificateur", after_verificateur)
    g.add_edge("correcteur", "humain")
    g.add_conditional_edges("humain", after_humain)
    g.add_edge("testeur", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
