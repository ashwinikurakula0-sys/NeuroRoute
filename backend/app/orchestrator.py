"""Dynamic DAG build -> validate (Kahn) -> execute in dependency order -> confidence gate -> bounded escalation.
Model calls are SIMULATED deterministic adapters (labelled). Calculator tool and lexical retrieval are real."""
import zlib, re, ast, operator, time, uuid, os, copy
from . import intelligence as intel, routing, rag, guard, cache, live
from .optimizer import LinUCB
from .store import save
bandit = LinUCB([m["id"] for m in routing.MODELS]); POLICY = os.environ.get("NEUROROUTE_POLICY", "policy.json"); bandit.load(POLICY)
CFG = {"threshold": 0.75, "max_escalations": 1}
def u(*k): return zlib.crc32("|".join(map(str, k)).encode()) / 2**32
def sim_generate(m, prompt, level):
    p = min(.99, max(.05, m["quality"] + .15 - .12 * (level - 1))); ok = u("gen", prompt, m["id"]) < p
    conf = round(min(.99, max(.05, .8 * p + .2 * ok + (u("c", prompt, m["id"]) - .5) * .1)), 3)
    tok = len(prompt) // 4 + 100 * level + 50
    return dict(ok=ok, conf=conf, tokens=tok, latency=round(m["latency_ms"] * (.8 + .4 * u("l", prompt, m["id"]))), cost=round(tok / 1000 * m["cost_per_1k"], 6))
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in OPS:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and abs(b) > 100: raise ValueError("exponent too large")
        return OPS[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](_ev(n.operand))
    raise ValueError("unsupported expression")
def calc(text):
    m = re.search(r"(\d[\d\s.+\-*/()^]*[\d)])", text)
    if not m or not re.search(r"[+\-*/^]", m.group(1)): return None
    try: return _ev(ast.parse(m.group(1).replace("^", "**").strip(), mode="eval").body)
    except Exception: return None
def retrieve(prompt, doc, k=2): return rag.rank(prompt, rag.chunk(doc), k)
est = lambda mm, prompt, level: (len(prompt) // 4 + 100 * level + 50) / 1000 * mm["cost_per_1k"]
def validate(nodes):
    ids = {n["id"] for n in nodes}; indeg = {n["id"]: 0 for n in nodes}; order = []
    for n in nodes:
        for d in n["deps"]:
            if d not in ids: raise ValueError(f"missing dependency {d}")
            indeg[n["id"]] += 1
    ready = [i for i, v in indeg.items() if v == 0]
    while ready:
        i = ready.pop(0); order.append(i)
        for n in nodes:
            if i in n["deps"]:
                indeg[n["id"]] -= 1
                if indeg[n["id"]] == 0: ready.append(n["id"])
    if len(order) != len(nodes): raise ValueError("graph contains a cycle")
    return order
def _base(prompt, strategy, nodes, **kw):
    r = dict(id=str(uuid.uuid4()), prompt=prompt[:500], strategy=strategy, mode="DEMO-SIMULATED-MODELS", graph=dict(nodes=nodes, edges=[[x, n["id"]] for n in nodes for x in n["deps"]]),
             escalations=0, sim_latency_ms=0, tokens=0, cost_usd=0, energy_wh=0, cached=False, guard_flags=[], final_model=None, retrieved=None, calc_result=None, verification_agreed=None, analysis={"level": 0, "classifier_confidence": 0, "domains": [], "risk": False, "modalities": ["text"], "notes": []}, routing={"model": None, "explanation": ""})
    r.update(kw); return r
def run(prompt, strategy="auto", doc=None, persist=True, learn=True, budget=None, use_cache=False, on_event=None):
    gs = guard.scan(prompt); prompt = gs["redacted"]
    if gs["blocked"]:
        n = dict(id="guard", type="safety_guard", deps=[], model=None, status="failed", error="prompt injection detected", output=f"flags={gs['flags']}", sim_latency_ms=0, tokens=0, cost_usd=0)
        rec = _base(prompt, strategy, [n], decision="blocked", confidence=0, success=False, answer="Request blocked by safety guard (prompt injection pattern).", guard_flags=gs["flags"])
        if on_event: on_event({"event": "node", "node": n})
        if persist: save(rec)
        return rec
    if use_cache and not doc:
        hit = cache.lookup(prompt)
        if hit:
            src, sim = hit; n = dict(id="cache", type="semantic_cache", deps=[], model=None, status="done", output=f"semantic hit, cosine {sim:.2f}; models skipped", sim_latency_ms=0, tokens=0, cost_usd=0)
            rec = dict(copy.deepcopy(src), id=str(uuid.uuid4()), cached=True, cache_similarity=round(sim, 3), sim_latency_ms=0, tokens=0, cost_usd=0, energy_wh=0, graph=dict(nodes=[n], edges=[]))
            if on_event: on_event({"event": "node", "node": n})
            if persist: save(rec)
            return rec
    a = intel.analyze(prompt, bool(doc)); ctx = routing.context(a)
    arm = bandit.choose(ctx) if strategy == "adaptive" and not bandit.safe else None
    d = routing.route(a, strategy, arm); m = routing.BY_ID[d["model"]]
    if budget is not None and est(m, prompt, a["level"]) > budget:
        ok_ = [x for x in routing.MODELS if x["available"] and est(x, prompt, a["level"]) <= budget]
        m = max(ok_, key=lambda x: x["quality"]) if ok_ else min(routing.MODELS, key=lambda x: est(x, prompt, a["level"]))
        d["model"] = m["id"]; d["explanation"] += f" Budget cap ${budget} forced {m['id']}."
    verify = a["level"] >= 3 or a["risk"]
    nodes = [dict(id="guard", type="safety_guard", deps=[], model=None), dict(id="analyze", type="analyzer", deps=["guard"], model=None)]; prev = "analyze"
    if doc: nodes.append(dict(id="retrieve", type="retrieval", deps=[prev], model=None)); prev = "retrieve"
    if calc(prompt) is not None: nodes.append(dict(id="calc", type="calculator_tool", deps=[prev], model=None)); prev = "calc"
    nodes.append(dict(id="generate", type="llm", deps=[prev], model=m["id"])); prev = "generate"
    if verify: nodes.append(dict(id="verify", type="verifier", deps=[prev], model=None)); prev = "verify"
    nodes.append(dict(id="gate", type="confidence_gate", deps=[prev], model=None))
    st = dict(gen=None, conf=None, verdict=None, esc=0, text=None)
    def exec_node(n):
        t0 = time.time(); n.update(status="running", started=t0); out, sim = "", dict(latency=0, tokens=0, cost=0)
        try:
            if n["type"] == "safety_guard": out = f"flags={gs['flags']} (PII redacted before processing)" if gs["flags"] else "clean"
            elif n["type"] == "analyzer": out = f"level {a['level']} conf {a['classifier_confidence']} domains {a['domains']}"
            elif n["type"] == "retrieval": st["ret"] = retrieve(prompt, doc); out = f"{len(st['ret'])} chunks (lexical overlap, no embeddings)"
            elif n["type"] == "calculator_tool": st["calc"] = calc(prompt); out = f"safe AST evaluator result = {st['calc']}"
            elif n["type"] == "llm":
                mm = routing.BY_ID[n["model"]]; g = sim_generate(mm, prompt, a["level"]); st["gen"], st["conf"], st["verdict"] = g, g["conf"], None
                sim = g; out = f"[SIMULATED] {mm['id']} answer draft; self-conf {g['conf']}"; st["text"] = out
                if mm["id"] == "local-llm" and live.enabled():
                    try:
                        r_ = live.generate(prompt); g = dict(ok=bool(r_["text"].strip()), conf=0.6, tokens=r_["tokens"], latency=r_["latency"], cost=0.0); st["gen"], st["conf"] = g, 0.6; sim = g
                        out = f"[LIVE ollama:{r_['model']}] {r_['text'][:300]} (confidence UNVERIFIED)"; st["text"] = r_["text"]
                    except Exception as e: out += f" (live call failed, simulated: {e})"
            elif n["type"] == "verifier":
                g = st["gen"]; agree = g["ok"] if u("v", prompt, n["id"]) < .9 else (not g["ok"])
                st["verdict"] = bool(agree); st["conf"] = round(.6 * g["conf"] + .4 * (1.0 if agree else 0.0), 3)
                sim = dict(latency=400, tokens=120, cost=round(.12 * routing.BY_ID["reasoning-llm"]["cost_per_1k"], 6))
                out = f"[SIMULATED] independent verifier: {'agree' if agree else 'disagree'}; combined conf {st['conf']}"
            elif n["type"] == "confidence_gate":
                if st["conf"] >= CFG["threshold"]: st["decision"] = "return"
                elif st["esc"] < CFG["max_escalations"] and (budget is None or tot("cost_usd") + est(max(routing.MODELS, key=lambda x: x["quality"]), prompt, a["level"]) <= budget) and any(x["id"] != st["gen_model"] and x["quality"] > routing.BY_ID[st["gen_model"]]["quality"] for x in routing.MODELS): st["decision"] = "escalate"
                else: st["decision"] = "uncertain"
                out = f"conf {st['conf']} vs threshold {CFG['threshold']} -> {st['decision']}"
            n.update(status="done")
        except Exception as e: n.update(status="failed", error=str(e)); out = "error"
        n.update(ended=time.time(), output=out, sim_latency_ms=sim["latency"], tokens=sim["tokens"], cost_usd=sim["cost"])
        if on_event: on_event({"event": "node", "node": dict(n)})
    tot = lambda k: round(sum(x.get(k, 0) for x in nodes), 6)
    st["gen_model"] = m["id"]; done = set()
    while True:
        order = validate(nodes)
        for i in order:
            if i in done: continue
            n = next(x for x in nodes if x["id"] == i); exec_node(n); done.add(i)
            if n["type"] == "confidence_gate" and st["decision"] == "escalate":
                bigger = max((x for x in routing.MODELS if x["available"]), key=lambda x: x["quality"]); st["esc"] += 1; st["gen_model"] = bigger["id"]
                g2, v2, gt = f"generate_esc{st['esc']}", f"verify_esc{st['esc']}", f"gate_esc{st['esc']}"
                nodes += [dict(id=g2, type="llm", deps=[n["id"]], model=bigger["id"]), dict(id=v2, type="verifier", deps=[g2], model=None), dict(id=gt, type="confidence_gate", deps=[v2], model=None)]
                break
        else: break
    ok = bool(st["gen"]["ok"])
    live_used = any(str(x.get("output", "")).startswith("[LIVE") for x in nodes)
    rec = _base(prompt, strategy, nodes, analysis=a, routing=d, guard_flags=gs["flags"], energy_wh=round(sum(x["tokens"] * routing.BY_ID[x["model"]]["energy_wh_per_1k"] / 1000 for x in nodes if x.get("model")), 6),
               decision=st["decision"], confidence=st["conf"],
               verification_agreed=st["verdict"], final_model=st["gen_model"], escalations=st["esc"], success=ok, answer=st["text"], mode="LIVE+SIMULATED-MIX" if live_used else "DEMO-SIMULATED-MODELS",
               sim_latency_ms=tot("sim_latency_ms"), tokens=tot("tokens"), cost_usd=tot("cost_usd"), calc_result=st.get("calc"),
               retrieved=st.get("ret"))
    if learn and strategy == "adaptive":
        bandit.update(d["model"], ctx, (1.0 if ok else 0.0) - 20 * rec["cost_usd"]); bm = routing.BY_ID[routing.route(a, "balanced")["model"]]; bg = sim_generate(bm, prompt, a["level"])
        if bandit.guard((1.0 if ok else 0.0) - 20 * rec["cost_usd"], (1.0 if bg["ok"] else 0.0) - 20 * bg["cost"]): rec["rollback_triggered"] = True
        if persist: bandit.save(POLICY)
    if persist and use_cache and not doc and rec["decision"] == "return": cache.put(prompt, rec)
    if persist: save(rec)
    return rec
