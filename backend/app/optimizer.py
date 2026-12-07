"""LinUCB contextual bandit over generation models. In-memory state; reset() restores baseline (no learning)."""
import numpy as np, json, collections
class LinUCB:
    def __init__(self, arms, d=6, alpha=0.6):
        self.arms, self.d, self.alpha = list(arms), d, alpha; self.reset()
    def reset(self):
        self.A = {a: np.eye(self.d) for a in self.arms}; self.b = {a: np.zeros(self.d) for a in self.arms}
        self.n = {a: 0 for a in self.arms}; self.updates = 0; self.safe = False; self.rollbacks = 0
        self.ad = collections.deque(maxlen=30); self.bl = collections.deque(maxlen=30)
    def choose(self, ctx, eligible=None):
        x = np.array(ctx); best, bv = None, -1e9
        for a in (eligible or self.arms):
            Ai = np.linalg.inv(self.A[a]); th = Ai @ self.b[a]
            v = th @ x + self.alpha * np.sqrt(x @ Ai @ x)
            if v > bv: best, bv = a, v
        return best
    def update(self, arm, ctx, reward):
        x = np.array(ctx); self.A[arm] += np.outer(x, x); self.b[arm] += reward * x; self.n[arm] += 1; self.updates += 1
    def status(self):
        return {"algorithm": "LinUCB", "alpha": self.alpha, "updates": self.updates, "pulls": self.n, "safe_mode": self.safe, "rollbacks": self.rollbacks,
                "recent_adaptive_reward": round(float(np.mean(self.ad)), 3) if self.ad else None, "recent_baseline_reward": round(float(np.mean(self.bl)), 3) if self.bl else None}
    def guard(self, adaptive_reward, baseline_reward, margin=0.05, window=20):
        """Rollback: if adaptive policy underperforms the balanced baseline over a window, discard learned state and enter safe mode."""
        self.ad.append(adaptive_reward); self.bl.append(baseline_reward)
        if len(self.ad) >= window and np.mean(self.ad) < np.mean(self.bl) - margin:
            rb = self.rollbacks + 1; self.reset(); self.safe = True; self.rollbacks = rb; return True
        return False
    def save(self, path):
        json.dump({"A": {a: v.tolist() for a, v in self.A.items()}, "b": {a: v.tolist() for a, v in self.b.items()}, "n": self.n, "updates": self.updates, "safe": self.safe, "rollbacks": self.rollbacks}, open(path, "w"))
    def load(self, path):
        try: d = json.load(open(path))
        except Exception: return
        self.A = {a: np.array(v) for a, v in d["A"].items()}; self.b = {a: np.array(v) for a, v in d["b"].items()}; self.n, self.updates, self.safe, self.rollbacks = d["n"], d["updates"], d["safe"], d["rollbacks"]
