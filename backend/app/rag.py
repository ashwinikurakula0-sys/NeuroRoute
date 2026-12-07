"""Retrieval: sentence-window chunking + TF-IDF vectors + cosine ranking; upload store (txt/md/pdf). Dense embeddings optional."""
import re, uuid
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
DOCS = {}
MAX_BYTES = 1_000_000
def chunk(text, size=300):
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
        if len(cur) + len(s) > size and cur: out.append(cur.strip()); cur = ""
        cur += s + " "
    if cur.strip(): out.append(cur.strip())
    return out
def rank(q, chunks, k=3):
    if not chunks: return []
    try:
        v = TfidfVectorizer(stop_words="english").fit(chunks + [q]); s = cosine_similarity(v.transform([q]), v.transform(chunks))[0]
    except ValueError: s = [0.0] * len(chunks)
    idx = sorted(range(len(chunks)), key=lambda i: -s[i])[:k]
    return [{"score": round(float(s[i]), 3), "chunk": chunks[i], "index": i} for i in idx]
def add(name, data: bytes):
    if len(data) > MAX_BYTES: raise ValueError("file too large (1MB limit)")
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in ("txt", "md"): text = data.decode("utf-8", errors="replace")
    elif ext == "pdf":
        try:
            import io, pypdf; text = "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(data)).pages)
        except ImportError: raise ValueError("PDF support needs: pip install pypdf")
    else: raise ValueError("unsupported type; use .txt .md .pdf")
    i = uuid.uuid4().hex[:8]; DOCS[i] = {"name": name[:100], "text": text, "chunks": chunk(text)}; return i
def query(q, doc_id=None, k=3):
    docs = {doc_id: DOCS[doc_id]} if doc_id else DOCS
    pool = [(d, c) for d, v in docs.items() for c in v["chunks"]]
    return [dict(r, doc=pool[r["index"]][0]) for r in rank(q, [c for _, c in pool], k)]
