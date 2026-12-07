"""Semantic cache: TF-IDF cosine similarity over previously answered prompts; hit skips all model cost."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
STORE = []
def put(p, rec): STORE.append((p, rec)); del STORE[:-200]
def clear(): STORE.clear()
def lookup(p, thr=0.85):
    if not STORE: return None
    try:
        keys = [s[0] for s in STORE]; v = TfidfVectorizer().fit(keys + [p]); sims = cosine_similarity(v.transform([p]), v.transform(keys))[0]
    except ValueError: return None
    i = int(sims.argmax()); return (STORE[i][1], float(sims[i])) if sims[i] >= thr else None
