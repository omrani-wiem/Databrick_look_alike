"""Évaluation en aveugle. Usage : python eval.py truth.json [N_REP] [SLEEP_S]
truth.json (fichier local HORS des outils de l'agent) : {"b_a1b2c3": "null_spike", "b_d4e5f6": null, ...}
(null = lot sain). Exporte-le depuis Databricks : {alias: expected(alias)}.
"""
import json, sys, time
import pandas as pd
from graph import build_app


def main(path, n_rep=2, sleep=20):
    truth = json.load(open(path))
    app, rows = build_app(), []
    for a, exp in truth.items():
        for rep in range(n_rep):
            t0 = time.time()
            out = app.invoke({"batch": a}, {"configurable": {"thread_id": f"{a}-{rep}"}})
            d, v = out.get("diagnosis"), out.get("verification")
            pred = d["root_cause"] if d else None
            rows.append({"alias": a, "truth": exp, "rep": rep, "pred": pred,
                         "ok": pred == exp, "evidence_ok": v["ok"] if v else None,
                         "retries": out.get("retries", 0), "s": round(time.time() - t0, 1),
                         "symptoms": d["symptoms"] if d else None})
            time.sleep(sleep)   # quota Groq (TPM)
    r = pd.DataFrame(rows)
    print(r.to_string())
    print("Cause racine correcte :", r.ok.mean(), "| preuves conformes :", r.evidence_ok.dropna().mean())
    r.to_csv("eval_results.csv", index=False)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 2, int(a[3]) if len(a) > 3 else 20)
