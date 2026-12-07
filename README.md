# NeuroRoute v0.2 — Adaptive, Safe, Self-Auditing Inference Router (SNH-AI-02)

> **Honesty notice:** model answers, latency, cost and energy come from **deterministic SIMULATED adapters** and are labelled so. Only `local-llm` can run for real (Ollama, `NEUROROUTE_MODE=live`); that path is implemented but **not tested** (no Ollama available). No LiteLLM/API-model adapter exists.

## Run (PowerShell)
    cd backend; python -m venv .venv; .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m uvicorn app.main:app --reload --port 8000     # http://localhost:8000 , /docs
    python -m pytest -q                                      # 20 passed when packaged
Optional: `$env:NEUROROUTE_ADMIN_KEY="secret"` protects upload, policy reset and model toggles (enter key in the header box). Docker files and CI workflow are included but were **not executed**.

## Features
| Feature | Status |
|---|---|
| Complexity classifier (TF-IDF+LR, 56 examples) + rule overrides | real; held-out acc ~0.71, ECE ~0.22 (`/api/v1/calibration`, 6-fold CV, LR vs Naive Bayes) |
| Weighted routing, 5 strategies, hard constraints, **budget cap**, explanations | real logic |
| Dynamic DAG, Kahn validation, node events streamed over **SSE** to a live graph | real |
| **Safety guard node**: prompt-injection block + PII redaction before models/logs | regex-based, not a full defence |
| **Semantic cache** (TF-IDF cosine >=0.85) skips all model cost | real |
| RAG: .txt/.md/.pdf upload (1MB, type-checked), chunking, TF-IDF cosine ranking | real; no dense embeddings/vector DB |
| Confidence gate + verifier + bounded escalation | gate logic real; verifier simulated |
| **LinUCB** policy persisted to disk, **rollback guard** vs balanced baseline, reset | real |
| **Counterfactual replay**: one prompt under 6 strategies, cheapest successful | simulated outcomes |
| **Energy estimate** per request | assumed Wh/1k-token constants, not measured |
| Strategy Lab: adaptive trains on separate variants, all scored on unseen variants, 95% CI | simulated outcomes |
| Admin key, rate limit, CORS allow-list | basic |

## Known limitations
Simulated models; 56-example classifier, poorly calibrated; lab prompts share text with classifier training data; in our run adaptive routing did **not** beat the balanced baseline (success 0.90 vs 0.90; cost/task $0.00335 vs $0.00331); no React/TypeScript, LangGraph, LiteLLM, Postgres/Redis, migrations, dense embeddings, sandboxed code tool, PPTX or judge Q&A.
