"""Request Intelligence: TF-IDF + LogisticRegression complexity model, rule overrides, domain/risk/modality."""
import csv, re, pathlib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
DATA = pathlib.Path(__file__).resolve().parents[2] / "datasets" / "complexity.csv"
RISK = re.compile(r"\b(medical|medication|diagnos\w*|dosage|legal|lawsuit|invest\w*|surgery|overdose|prescription)\b", re.I)
DOMAINS = {"programming": r"\b(code|python|function|bug|api|sql|schema)\b",
           "mathematics": r"\b(solve|integral|equation|prove|calculate|percent)\b|\d\s*[-+*/^]\s*\d",
           "document_qa": r"\b(document|pdf|uploaded|according to)\b",
           "research": r"\b(research|survey|literature|compare)\b",
           "business_analysis": r"\b(sales|pricing|revenue|quarterly)\b",
           "high_risk": RISK.pattern}
_model = None
def load_rows():
    with open(DATA, encoding="utf-8") as f:
        return [(r["text"], int(r["level"])) for r in csv.DictReader(f)]
def make(): return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=1000))
def model():
    global _model
    if _model is None:
        rows = load_rows(); _model = make()
        _model.fit([t for t, _ in rows], [l for _, l in rows])
    return _model
def analyze(prompt: str, has_doc: bool = False) -> dict:
    m = model(); proba = m.predict_proba([prompt])[0]
    level = int(m.classes_[proba.argmax()]); conf = float(proba.max()); notes = []
    risk = bool(RISK.search(prompt))
    if risk and level < 4: level = 4; notes.append("rule override: risk keyword -> level 4")
    if has_doc and level < 2: level = 2; notes.append("rule override: document context -> level>=2")
    if conf < 0.40 and level < 4: level += 1; notes.append("uncertainty handling: low classifier confidence -> level+1")
    domains = [d for d, p in DOMAINS.items() if re.search(p, prompt, re.I)] or ["general_knowledge"]
    return {"level": level, "classifier_confidence": round(conf, 3), "domains": domains, "risk": risk,
            "modalities": ["text"] + (["documents"] if has_doc else []), "notes": notes}
