"""Revue d'un changement (git diff). Usage :
    python review.py                      # changements non commités vs HEAD
    python review.py --base origin/main   # vs une autre référence (ex. une pull request)
    python review.py --no-llm             # constats déterministes seulement
Code de sortie 1 si le plancher DÉTERMINISTE est "block" (régression sur un lot connu, faux positif sur la référence).
"""
import argparse
import sys
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END

from agents import relecteur as rv


class ReviewState(TypedDict, total=False):
    base: str
    no_llm: bool
    diff: str
    truncated: bool
    changed_files: list
    old_cfg: dict
    new_cfg: dict
    rule_changes: list
    const_changes: list
    impact: dict
    llm_review: Optional[dict]
    llm_error: Optional[str]
    det_verdict: str
    verdict: str
    reasons: list
    risks: list
    report: str


def build_review_graph():
    g = StateGraph(ReviewState)
    for name, fn in [("collect_diff", rv.collect_diff), ("analyse_regles", rv.analyse_regles),
                     ("impact_lots", rv.impact_lots), ("relecteur", rv.relecteur),
                     ("garde_fous", rv.garde_fous), ("rapport", rv.rapport)]:
        g.add_node(name, fn)
    g.set_entry_point("collect_diff")
    g.add_conditional_edges("collect_diff", lambda s: "analyse_regles" if s["changed_files"] else END)
    for a, b in [("analyse_regles", "impact_lots"), ("impact_lots", "relecteur"),
                 ("relecteur", "garde_fous"), ("garde_fous", "rapport"), ("rapport", END)]:
        g.add_edge(a, b)
    return g.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", help="écrire le rapport dans ce fichier (markdown)")
    a = ap.parse_args()
    res = build_review_graph().invoke({"base": a.base, "no_llm": a.no_llm})
    if "report" not in res:
        print("Aucun changement à relire.")
        return 0
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(res["report"])
    sys.stdout.reconfigure(encoding="utf-8")
    print(res["report"])
    return 1 if res["det_verdict"] == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
