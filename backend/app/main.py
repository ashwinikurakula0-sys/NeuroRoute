import json, os, pathlib, queue, threading, time, collections
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from . import orchestrator as o, routing, store, lab, rag, live, calibration, cache
app = FastAPI(title="NeuroRoute", version="0.2.0", description="Adaptive inference routing. Model outputs are simulated unless LIVE Ollama mode is active.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"], allow_methods=["*"], allow_headers=["*"])
HITS = collections.defaultdict(list)
@app.middleware("http")
async def limiter(req, call):
    ip = req.client.host if req.client else "?"; now = time.time(); h = [t for t in HITS[ip] if now - t < 60]
    if len(h) >= int(os.environ.get("RATE_LIMIT", "300")): return JSONResponse({"detail": "rate limit exceeded"}, 429)
    h.append(now); HITS[ip] = h; return await call(req)
def admin(x_api_key: Optional[str] = Header(None)):
    k = os.environ.get("NEUROROUTE_ADMIN_KEY")
    if k and x_api_key != k: raise HTTPException(401, "admin key required (X-API-Key)")
class Req(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    strategy: Literal["auto", "cost", "balanced", "quality", "latency", "reliability", "adaptive", "fixed:small-llm", "fixed:local-llm", "fixed:reasoning-llm"] = "auto"
    document_text: Optional[str] = Field(None, max_length=20000)
    doc_id: Optional[str] = None
    budget_usd: Optional[float] = Field(None, ge=0)
    use_cache: bool = True
class Fb(BaseModel):
    execution_id: str; rating: int = Field(ge=-1, le=1)
class Avail(BaseModel): available: bool
def _doc(r):
    if r.doc_id:
        if r.doc_id not in rag.DOCS: raise HTTPException(404, "unknown doc_id")
        return rag.DOCS[r.doc_id]["text"]
    return r.document_text
def _kw(r): return dict(doc=_doc(r), budget=r.budget_usd, use_cache=r.use_cache)
@app.get("/health")
def health(): return {"status": "ok", "mode": "live" if live.enabled() else "demo"}
@app.get("/ready")
def ready(): store.recent(1); return {"ready": True}
@app.post("/api/v1/inference")
def inference(r: Req): return o.run(r.prompt, r.strategy, **_kw(r))
@app.post("/api/v1/inference/stream")
def stream(r: Req):
    q = queue.Queue(); kw = _kw(r)
    def work():
        try: q.put({"event": "done", "record": o.run(r.prompt, r.strategy, on_event=q.put, **kw)})
        except Exception as e: q.put({"event": "error", "detail": str(e)})
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    def gen():
        while (e := q.get()) is not None: yield f"data: {json.dumps(e, default=str)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
@app.get("/api/v1/executions")
def executions(limit: int = 50): return store.recent(min(limit, 200))
@app.get("/api/v1/executions/{i}")
def execution(i: str):
    r = store.get(i)
    if not r: raise HTTPException(404, "not found")
    return r
@app.get("/api/v1/executions/{i}/graph")
def graph(i: str): return execution(i)["graph"]
@app.get("/api/v1/routing/explain/{i}")
def explain(i: str): r = execution(i); return {"analysis": r["analysis"], "routing": r["routing"], "guard_flags": r.get("guard_flags")}
@app.get("/api/v1/models")
def models(): return routing.MODELS
@app.get("/api/v1/models/health")
def mhealth(): return {"ollama_models": live.models(), "live_mode_active": live.enabled(), "simulated_models": [m["id"] for m in routing.MODELS]}
@app.post("/api/v1/models/{mid}/availability", dependencies=[Depends(admin)])
def avail(mid: str, a: Avail):
    if mid not in routing.BY_ID: raise HTTPException(404, "unknown model")
    if not a.available and sum(m["available"] for m in routing.MODELS) <= 1 and routing.BY_ID[mid]["available"]: raise HTTPException(400, "cannot disable the last model")
    routing.BY_ID[mid]["available"] = a.available; return routing.BY_ID[mid]
@app.post("/api/v1/feedback")
def feedback(f: Fb):
    if not store.set_feedback(f.execution_id, f.rating): raise HTTPException(404, "not found")
    return {"ok": True}
@app.get("/api/v1/optimization/status")
def opt(): return o.bandit.status()
@app.post("/api/v1/optimization/reset", dependencies=[Depends(admin)])
def reset(): o.bandit.reset(); o.bandit.save(o.POLICY); return {"reset": True}
@app.post("/api/v1/strategy-lab/run")
def run_lab(): return lab.run_lab()
@app.post("/api/v1/counterfactual")
def cf(r: Req): return lab.counterfactual(r.prompt, _doc(r))
@app.get("/api/v1/calibration")
def calib(): return calibration.report()
@app.post("/api/v1/documents/upload", dependencies=[Depends(admin)])
async def upload(file: UploadFile = File(...)):
    data = await file.read(rag.MAX_BYTES + 1)
    try: i = rag.add(file.filename or "upload.txt", data)
    except ValueError as e: raise HTTPException(415 if "type" in str(e) or "PDF" in str(e) else 413, str(e))
    return {"doc_id": i, "chunks": len(rag.DOCS[i]["chunks"])}
@app.get("/api/v1/documents")
def docs(): return [{"doc_id": k, "name": v["name"], "chunks": len(v["chunks"])} for k, v in rag.DOCS.items()]
class Q(BaseModel):
    query: str = Field(min_length=1, max_length=1000); doc_id: Optional[str] = None
@app.post("/api/v1/rag/query")
def rquery(q: Q): return rag.query(q.query, q.doc_id)
@app.get("/api/v1/analytics/overview")
def overview():
    r = store.recent(200); n = len(r)
    if not n: return {"total": 0}
    lat = sorted(x["sim_latency_ms"] for x in r)
    return {"total": n, "success_rate": round(sum(x["success"] for x in r) / n, 3), "avg_sim_latency_ms": round(sum(lat) / n, 1), "p95_sim_latency_ms": lat[int(.95 * (n - 1))],
            "total_cost_usd": round(sum(x["cost_usd"] for x in r), 6), "total_energy_wh": round(sum(x.get("energy_wh", 0) for x in r), 5), "escalation_rate": round(sum(x["escalations"] > 0 for x in r) / n, 3),
            "cache_hits": sum(bool(x.get("cached")) for x in r), "blocked": sum(x.get("decision") == "blocked" for x in r), "pii_redactions": sum(any(f.startswith("pii") for f in x.get("guard_flags", [])) for x in r),
            "model_distribution": {m: sum(x["final_model"] == m for x in r) for m in {x["final_model"] for x in r}}}
@app.get("/")
def index(): return FileResponse(pathlib.Path(__file__).resolve().parents[2] / "frontend" / "index.html")
