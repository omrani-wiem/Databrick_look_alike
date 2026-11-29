"""AGENT 7 - Relecteur : revue d'un git diff (changement de seuil, nouvelle règle...).

Le code fait les constats (règles modifiées, impact sur les lots connus, plancher du verdict) ;
le LLM relit le diff et commente les risques, sans pouvoir descendre sous le plancher déterministe.
"""
import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

import rules as R

MAX_DIFF_CHARS = 12000
ORDER = {"approve": 0, "needs_changes": 1, "block": 2}
FIXTURES = Path("tests/generated/fixtures")
GENERATED = Path("tests/generated")


# ---------- schéma de sortie du LLM ----------
class Risk(BaseModel):
    severity: Literal["low", "medium", "high"]
    file: str = Field(description="fichier du diff concerné")
    description: str


class Review(BaseModel):
    verdict: Literal["approve", "needs_changes", "block"]
    summary: str
    risks: list[Risk]
    suggestions: list[str]


# ---------- git ----------
def _git(*args) -> str:
    p = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} : {p.stderr.strip()}")
    return p.stdout


def parse_config(src: str) -> dict:
    """Évalue les affectations simples de config.py sans exécuter le fichier (pas d'import, pas de builtins)."""
    ns = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                code = compile(ast.Expression(node.value), "<config>", "eval")
                ns[node.targets[0].id] = eval(code, {"__builtins__": {}}, dict(ns))
            except Exception:
                pass            # ex. os.getenv(...) : ignoré
    return ns


# ---------- nœuds déterministes ----------
def collect_diff(state: dict) -> dict:
    base = state.get("base") or "HEAD"
    spec = ["--", ".", ":(exclude)tests/generated", ":(exclude)*.json", ":(exclude)*.zip",
            ":(exclude)*.pyc", ":(exclude)**/__pycache__/**"]
    diff = _git("diff", "--no-color", "-U3", base, *spec)
    files = [f for f in _git("diff", "--name-only", base, *spec).splitlines() if f]
    truncated = len(diff) > MAX_DIFF_CHARS
    try:
        old_src = _git("show", f"{base}:config.py")
    except RuntimeError:
        old_src = ""
    new_src = Path("config.py").read_text(encoding="utf-8") if Path("config.py").exists() else ""
    return {"diff": diff[:MAX_DIFF_CHARS], "truncated": truncated, "changed_files": files,
            "old_cfg": parse_config(old_src), "new_cfg": parse_config(new_src)}


def analyse_regles(state: dict) -> dict:
    old, new = state["old_cfg"], state["new_cfg"]
    key = lambda r: (r[0], r[1], r[2])
    o = {key(r): r[3] for r in old.get("RULES", [])}
    n = {key(r): r[3] for r in new.get("RULES", [])}
    changes = []
    for k in sorted(set(o) | set(n)):
        cause, metric, mode = k
        if k in o and k in n and o[k] != n[k]:
            sense = "assouplie (moins d'alertes)" if n[k] > o[k] else "durcie (plus d'alertes)"
            changes.append({"kind": "modifiée", "rule": f"{cause} / {metric} ({mode})",
                            "old": o[k], "new": n[k], "detail": sense, "loosened": n[k] > o[k]})
        elif k in o and k not in n:
            changes.append({"kind": "supprimée", "rule": f"{cause} / {metric} ({mode})",
                            "old": o[k], "new": None, "detail": "règle retirée", "loosened": True})
        elif k in n and k not in o:
            changes.append({"kind": "ajoutée", "rule": f"{cause} / {metric} ({mode})",
                            "old": None, "new": n[k], "detail": "nouvelle règle", "loosened": False})
    consts = []
    for name in ("MAX_RETRIES", "JS_THRESHOLD", "GROQ_MODEL", "CAUSES", "CAUSE_TO_ACTION", "ROOT_CAUSES"):
        if old.get(name) != new.get(name) and (name in old or name in new):
            consts.append({"name": name, "old": old.get(name), "new": new.get(name)})
    return {"rule_changes": changes, "const_changes": consts}


def impact_lots(state: dict) -> dict:
    """Rejoue les NOUVELLES règles sur les lots connus (fixtures des tests générés) : régression ?"""
    new = state["new_cfg"]
    rules_new, causes_new = new.get("RULES"), new.get("CAUSES", {})
    out = {"lots": [], "reference_false_positive": [], "available": False}
    ref_file = FIXTURES / "reference.json"
    if not rules_new or not ref_file.exists():
        return {"impact": out}
    reference = json.loads(ref_file.read_text(encoding="utf-8"))
    out["available"] = True
    fp = R.evaluate(reference, reference, rules_new, causes_new)
    out["reference_false_positive"] = [f["check"] for f in fp]
    for p in sorted(GENERATED.glob("test_*.py")):
        m = re.fullmatch(r"test_(.+)_(b_[A-Za-z0-9]+)\.py", p.name)
        fx = FIXTURES / f"{m.group(2)}.json" if m else None
        if not m or not fx.exists():
            continue
        cause, alias = m.group(1), m.group(2)
        metrics = json.loads(fx.read_text(encoding="utf-8"))
        found = {f["check"] for f in R.evaluate(metrics, reference, rules_new, causes_new)
                 if f["role"] == "candidate_cause"}
        out["lots"].append({"alias": alias, "expected": cause, "detected": sorted(found),
                            "ok": cause in found})
    return {"impact": out}


# ---------- LLM ----------
PROMPT = """Tu relis un changement dans un projet de surveillance de pipeline de données.
Les règles de détection sont des seuils : "metric > seuil". Un seuil plus haut détecte MOINS, un seuil plus bas
détecte PLUS (et risque des faux positifs). Les constats ci-dessous sont établis par du code : ne les contredis pas.

Fichiers modifiés : {files}
Changements de règles (constat du code) : {rule_changes}
Autres constantes modifiées : {const_changes}
Impact sur les lots connus (constat du code) : {impact}

Diff{trunc} :
{diff}

Donne un verdict (approve / needs_changes / block), un résumé en 2 phrases, les risques concrets (avec le fichier
du diff concerné) et des suggestions précises. N'invente ni fichier, ni valeur, ni test. Si le changement est
anodin, dis-le (approve, aucun risque)."""

_structured = None   # crochet de test : un objet avec .invoke(prompt) -> Review


def _ask(prompt: str) -> Review:
    """Mode JSON d'abord (fiable avec gpt-oss sur Groq), appel d'outil structuré en repli."""
    if _structured is not None:
        return _structured.invoke(prompt)
    from agents.llm import make_llm
    llm = make_llm()
    schema = json.dumps(Review.model_json_schema(), ensure_ascii=False)
    json_prompt = (prompt + "\n\nRéponds UNIQUEMENT par un objet JSON (aucun texte autour) conforme à ce schéma :\n"
                   + schema)
    try:
        msg = llm.bind(response_format={"type": "json_object"}).invoke(json_prompt)
        m = re.search(r"\{.*\}", msg.content, re.S)
        return Review.model_validate_json(m.group(0))
    except Exception:
        return llm.with_structured_output(Review).invoke(prompt)


def relecteur(state: dict) -> dict:
    if state.get("no_llm"):
        return {"llm_review": None, "llm_error": "LLM désactivé (--no-llm)"}
    try:
        rev = _ask(PROMPT.format(
            files=state["changed_files"], rule_changes=state["rule_changes"],
            const_changes=state["const_changes"], impact=state["impact"],
            trunc=" (tronqué)" if state["truncated"] else "", diff=state["diff"]))
        return {"llm_review": rev.model_dump(), "llm_error": None}
    except Exception as e:           # clé absente, quota, sortie invalide : la revue déterministe reste valable
        return {"llm_review": None, "llm_error": f"{type(e).__name__}: {str(e)[:200]}"}


# ---------- garde-fous + rapport ----------
def garde_fous(state: dict) -> dict:
    imp = state["impact"]
    reasons, floor = [], "approve"
    lost = [l for l in imp["lots"] if not l["ok"]]
    if lost:
        floor = "block"
        reasons.append("régression : cause non détectée sur " + ", ".join(
            f"{l['alias']} (attendu {l['expected']})" for l in lost))
    if imp["reference_false_positive"]:
        floor = "block"
        reasons.append("faux positif sur le lot de référence : " + ", ".join(imp["reference_false_positive"]))
    if floor != "block" and any(c["loosened"] for c in state["rule_changes"]):
        floor = "needs_changes"
        reasons.append("seuil assoupli ou règle supprimée : moins d'alertes, à justifier")

    llm = state.get("llm_review")
    verdict = floor
    risks = []
    if llm:
        if ORDER[llm["verdict"]] > ORDER[verdict]:
            verdict = llm["verdict"]
        allowed = set(state["changed_files"]) | {"general"}
        risks = [r for r in llm["risks"] if r["file"] in allowed]   # pas de fichier inventé
    return {"det_verdict": floor, "verdict": verdict, "reasons": reasons, "risks": risks}


def rapport(state: dict) -> dict:
    icon = {"approve": "✅", "needs_changes": "⚠️", "block": "⛔"}
    L = [f"# Revue automatique : {icon[state['verdict']]} {state['verdict']}",
         f"Plancher déterministe : **{state['det_verdict']}**. Fichiers : {', '.join(state['changed_files']) or 'aucun'}.", ""]
    if state["reasons"]:
        L += ["## Constats du code"] + [f"- {r}" for r in state["reasons"]] + [""]
    if state["rule_changes"] or state["const_changes"]:
        L += ["## Règles modifiées", "", "| Règle | Avant | Après | Effet |", "| --- | --- | --- | --- |"]
        for c in state["rule_changes"]:
            L.append(f"| {c['rule']} | {c['old']} | {c['new']} | {c['kind']} : {c['detail']} |")
        for c in state["const_changes"]:
            L.append(f"| {c['name']} | {c['old']} | {c['new']} | constante modifiée |")
        L.append("")
    imp = state["impact"]
    if imp["available"]:
        L += ["## Impact sur les lots connus", "", "| Lot | Cause attendue | Détectée | OK |", "| --- | --- | --- | --- |"]
        for l in imp["lots"]:
            L.append(f"| {l['alias']} | {l['expected']} | {', '.join(l['detected']) or '-'} | {'oui' if l['ok'] else 'NON'} |")
        if not imp["lots"]:
            L.append("| (aucun test généré pour l'instant) | | | |")
        L.append("")
    else:
        L += ["## Impact sur les lots connus", "Non évalué : pas de fixtures (`tests/generated/fixtures`).", ""]
    llm = state.get("llm_review")
    L.append("## Revue du LLM")
    if llm:
        L += [llm["summary"], ""]
        for r in state["risks"]:
            L.append(f"- **{r['severity']}** `{r['file']}` : {r['description']}")
        if llm["suggestions"]:
            L += ["", "Suggestions :"] + [f"- {s}" for s in llm["suggestions"]]
    else:
        L.append(f"Non disponible : {state.get('llm_error')}")
    if state["truncated"]:
        L += ["", f"_Diff tronqué à {MAX_DIFF_CHARS} caractères._"]
    return {"report": "\n".join(L)}