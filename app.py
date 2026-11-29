"""Interface locale (sans authentification). Lancer : streamlit run app.py"""
import time
import pandas as pd
import streamlit as st
from langgraph.types import Command

import mlflow_tools as tools
from graph import build_app

st.set_page_config(page_title="DataOps Agents", page_icon="🔎", layout="wide")
st.title("🔎 Investigation d'anomalies de données")
st.caption("5 agents : détecteur → investigateur → diagnostiqueur → vérificateur → correcteur → validation humaine")

# --- état de session ---
ss = st.session_state
ss.setdefault("graph", build_app())
ss.setdefault("run", None)        # {"batch", "cfg", "res", "decision"}


@st.cache_data(ttl=300, show_spinner="Lecture des lots dans MLflow…")
def aliases():
    return tools.list_aliases()


# --- barre latérale ---
with st.sidebar:
    st.header("Lot à analyser")
    try:
        batch = st.selectbox("Alias du lot", aliases())
    except Exception as e:
        st.error(f"MLflow inaccessible : {e}")
        st.stop()
    go = st.button("▶ Analyser", type="primary", use_container_width=True)
    if st.button("↻ Recharger les lots", use_container_width=True):
        aliases.clear()
        st.rerun()

if go:
    cfg = {"configurable": {"thread_id": f"{batch}-{int(time.time())}"}}
    with st.spinner("Les agents analysent le lot…"):
        try:
            res = ss.graph.invoke({"batch": batch}, cfg)
            ss.run = {"batch": batch, "cfg": cfg, "res": res, "decision": None}
        except Exception as e:
            ss.run = None
            st.error(f"Erreur pendant l'analyse : {e}")

run = ss.run
if not run:
    st.info("Choisis un lot dans la barre latérale puis clique sur **Analyser**.")
    st.stop()

res = run["res"]
st.subheader(f"Lot `{run['batch']}`")

# 1. Détecteur
findings = res.get("findings", [])
if not findings:
    st.success("✅ Aucune alerte : le lot est conforme.")
    st.stop()

st.markdown("### 1. Alertes (détecteur déterministe)")
st.dataframe(pd.DataFrame(findings).rename(columns={
    "check": "contrôle", "metric": "métrique", "value": "valeur", "ref": "référence", "role": "rôle"}),
    hide_index=True, use_container_width=True)

# 2. Diagnostic
d = res.get("diagnosis")
if d:
    st.markdown("### 2. Diagnostic (LLM, validé par Pydantic)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cause racine", d["root_cause"])
    c2.metric("Confiance", f"{d['confidence']:.0%}")
    c3.metric("Essais LLM", res.get("retries", 1))
    st.write(d["explanation"])
    if d["symptoms"]:
        st.write("**Symptômes :** " + ", ".join(d["symptoms"]))
    st.dataframe(pd.DataFrame(d["evidence"]), hide_index=True, use_container_width=True)

# 3. Vérification
v = res.get("verification")
if v:
    st.markdown("### 3. Vérificateur de preuves")
    if v["ok"]:
        st.success("✅ Toutes les preuves citées sont exactes.")
    else:
        st.error("❌ Preuves rejetées après les essais autorisés :")
        for e in v["errors"]:
            st.write(f"- {e}")

# 4. Plan de correction + validation humaine
interrupted = "__interrupt__" in res
plan = res.get("plan") or (res["__interrupt__"][0].value.get("plan") if interrupted else None)
if plan:
    st.markdown("### 4. Plan de correction proposé (non exécuté)")
    c1, c2 = st.columns(2)
    c1.metric("Action", plan["action"])
    c2.metric("Risque", plan["risk"])
    for i, s in enumerate(plan["steps"], 1):
        st.write(f"{i}. {s}")

    st.markdown("### 5. Validation humaine")
    if run["decision"]:
        ok = run["decision"]["approved"]
        (st.success if ok else st.warning)(
            f"{'✅ Plan approuvé' if ok else '⛔ Plan rejeté'}"
            + (f" — {run['decision']['comment']}" if run["decision"]["comment"] else ""))
        gt = (run.get("final") or {}).get("generated_test")
        if gt:
            st.markdown("### 6. Test de non-régression (agent Testeur)")
            if gt["status"] == "written":
                st.success(f"Test écrit : `{gt['path']}` — {gt['reason']}")
                try:
                    st.code(open(gt["path"], encoding="utf-8").read(), language="python")
                except OSError:
                    pass
                st.caption("Lance `pytest -q` pour le rejouer ; la CI GitHub le rejouera à chaque push.")
            else:
                st.warning(f"Aucun test écrit ({gt['status']}) : {gt['reason']}")
    elif interrupted:
        comment = st.text_input("Commentaire (optionnel)")
        a, b = st.columns(2)
        for label, approved, col in [("✅ Approuver", True, a), ("⛔ Rejeter", False, b)]:
            if col.button(label, use_container_width=True):
                decision = {"approved": approved, "comment": comment}
                run["final"] = ss.graph.invoke(Command(resume=decision), run["cfg"])
                run["decision"] = decision
                st.rerun()

with st.expander("Métriques du lot vs référence"):
    ev = res.get("evidence", {})
    m, r = ev.get("metrics", {}), ev.get("reference_metrics", {})
    st.dataframe(pd.DataFrame({"lot": m, "référence": {k: r.get(k) for k in m}}), use_container_width=True)
