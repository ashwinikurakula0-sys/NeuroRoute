"""Optional LIVE mode: real Ollama inference for local-llm when NEUROROUTE_MODE=live and a server answers. Untested without Ollama."""
import json, os, time, urllib.request
def _req(path, body=None, timeout=2.0):
    r = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + path, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f: return json.loads(f.read())
def models():
    try: return [m["name"] for m in _req("/api/tags", timeout=0.7)["models"]]
    except Exception: return []
def enabled(): return os.environ.get("NEUROROUTE_MODE", "demo") == "live" and bool(models())
def generate(prompt):
    name = models()[0]; t = time.time(); r = _req("/api/generate", {"model": name, "prompt": prompt, "stream": False}, timeout=120)
    return dict(text=r.get("response", ""), model=name, tokens=r.get("prompt_eval_count", 0) + r.get("eval_count", 0), latency=round((time.time() - t) * 1000))
