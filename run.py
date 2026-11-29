"""Usage : python run.py b_a1b2c3"""
import json, sys
from langgraph.types import Command
from graph import build_app


def main(batch: str):
    app = build_app()
    cfg = {"configurable": {"thread_id": batch}}
    res = app.invoke({"batch": batch}, cfg)
    if "__interrupt__" in res:
        print(json.dumps(res["__interrupt__"][0].value, indent=2, ensure_ascii=False))
        ok = input("\nApprouver ? (o/n) : ").strip().lower() == "o"
        res = app.invoke(Command(resume={"approved": ok, "comment": ""}), cfg)
        print("Décision :", res["human_decision"])
        print("Test généré :", res.get("generated_test"))
    else:
        print("Aucune alerte, ou diagnostic non vérifié :")
        print(json.dumps(res.get("diagnosis"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
