"""Model registry, strategy weights, routing score with hard constraints and explanations."""
MODELS = [  # DEMO registry: figures are configurable estimates, not measurements
    {"id": "small-llm", "provider": "demo-sim", "max_level": 2, "quality": 0.62, "cost_per_1k": 0.0002, "latency_ms": 250, "energy_wh_per_1k": 0.05, "modalities": ["text"], "available": True},
    {"id": "local-llm", "provider": "demo-sim(ollama slot)", "max_level": 3, "quality": 0.70, "cost_per_1k": 0.0, "latency_ms": 700, "energy_wh_per_1k": 0.4, "modalities": ["text"], "available": True},
    {"id": "reasoning-llm", "provider": "demo-sim(litellm slot)", "max_level": 4, "quality": 0.92, "cost_per_1k": 0.01, "latency_ms": 1800, "energy_wh_per_1k": 1.2, "modalities": ["text", "documents"], "available": True},
]
BY_ID = {m["id"]: m for m in MODELS}
STRATEGIES = {  # (w_quality, w_cost, w_latency)
    "cost": (0.3, 1.0, 0.2), "balanced": (0.6, 0.4, 0.3), "quality": (1.0, 0.05, 0.05),
    "latency": (0.4, 0.2, 1.0), "reliability": (0.9, 0.1, 0.1)}
def context(a):  # LinUCB context: level one-hot, risk, bias
    return [1.0 if a["level"] == i else 0.0 for i in (1, 2, 3, 4)] + [1.0 if a["risk"] else 0.0, 1.0]
def route(a, strategy="auto", bandit_arm=None):
    if strategy.startswith("fixed:"):
        return {"model": strategy[6:], "strategy": strategy, "scores": {}, "explanation": f"Fixed-model baseline: always {strategy[6:]}."}
    eff = strategy
    if strategy == "auto": eff = "quality" if (a["level"] >= 3 or a["risk"]) else "balanced"
    if strategy == "adaptive": eff = "balanced"
    cands = [m for m in MODELS if m["available"] and (m["max_level"] >= a["level"]) and ("documents" in m["modalities"] or "documents" not in a["modalities"])]
    note = ""
    if not cands:
        cands = [m for m in MODELS if m["available"]]; note = " No model satisfied hard constraints; fell back to all available."
    wq, wc, wl = STRATEGIES[eff]; mc = max(m["cost_per_1k"] for m in MODELS) or 1; ml = max(m["latency_ms"] for m in MODELS)
    scores = {m["id"]: round(wq * m["quality"] - wc * m["cost_per_1k"] / mc - wl * m["latency_ms"] / ml, 4) for m in cands}
    best = max(scores, key=scores.get)
    if bandit_arm in scores and strategy == "adaptive": best = bandit_arm
    why = f"Selected {best}: level {a['level']}, domains {a['domains']}, strategy '{eff}'. Hard constraints (capability/modality) filtered to {sorted(scores)}.{note}"
    if strategy == "adaptive": why += " Choice made by LinUCB policy over eligible arms." if bandit_arm in scores else " Safe mode/baseline: LinUCB policy not applied."
    return {"model": best, "strategy": eff if strategy != "adaptive" else "adaptive", "scores": scores, "explanation": why}
