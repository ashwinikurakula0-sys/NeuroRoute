"""Strategy Lab (SIMULATED outcomes). Fair protocol: adaptive LEARNS on train variants, then ALL strategies are scored on unseen eval variants with learning off."""
import numpy as np
from . import intelligence as intel, orchestrator as o
STRATS = ["fixed:small-llm", "fixed:reasoning-llm", "cost", "balanced", "quality", "adaptive"]
BASE = ["fixed:small-llm", "fixed:local-llm", "fixed:reasoning-llm", "cost", "balanced", "quality"]
def workload(): return [t for t, _ in intel.load_rows()]
def _m(recs):
    lat = [r["sim_latency_ms"] for r in recs]; n = len(recs); p = float(np.mean([r["success"] for r in recs]))
    return dict(success_rate=round(p, 3), ci95=round(1.96 * (p * (1 - p) / n) ** .5, 3), avg_cost_usd=round(float(np.mean([r["cost_usd"] for r in recs])), 6), avg_latency_ms=round(float(np.mean(lat)), 1),
                p95_latency_ms=round(float(np.percentile(lat, 95)), 1), escalation_rate=round(float(np.mean([r["escalations"] > 0 for r in recs])), 3), avg_tokens=round(float(np.mean([r["tokens"] for r in recs])), 1),
                avg_energy_wh=round(float(np.mean([r["energy_wh"] for r in recs])), 5), cost_per_success=round(sum(r["cost_usd"] for r in recs) / max(1, sum(r["success"] for r in recs)), 6))
def run_lab(passes=3, reps=5):
    tasks = workload(); ev = [f"{t} [eval {k}]" for k in range(reps) for t in tasks]; out = {}
    o.bandit.reset()
    for p in range(passes):
        for k in range(reps):
            for t in tasks: o.run(f"{t} [train {p}.{k}]", "adaptive", persist=False)
    for s in STRATS: out[s] = _m([o.run(t, s, persist=False, learn=False) for t in ev])
    return dict(tasks=len(ev), mode="SIMULATED model outcomes (deterministic); adaptive trained on separate variants, all strategies scored on unseen eval variants", results=out)
def counterfactual(prompt, doc=None):
    rows = {}
    for s in BASE:
        r = o.run(prompt, s, doc=doc, persist=False, learn=False); rows[s] = dict(model=r["final_model"], success=r["success"], cost_usd=r["cost_usd"], sim_latency_ms=r["sim_latency_ms"], energy_wh=r["energy_wh"], confidence=r["confidence"], escalations=r["escalations"])
    good = [k for k, v in rows.items() if v["success"]]; best = min(good, key=lambda k: rows[k]["cost_usd"]) if good else None
    return dict(mode="SIMULATED", per_strategy=rows, cheapest_successful=best)
