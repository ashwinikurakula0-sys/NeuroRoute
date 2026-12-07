"""Safety guard: prompt-injection detection (blocks) and PII redaction (before any model/log sees it)."""
import re
INJ = re.compile(r"ignore (all |any |previous |the |your )*(instructions|rules)|reveal (the |your )*(system )?prompt|disregard .{0,30}instructions|you are now (?:dan|unrestricted)", re.I)
PII = {"email": r"[\w.+-]+@[\w-]+\.[\w.]+", "card": r"\b(?:\d[ -]?){13,16}\b", "phone": r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"}
def scan(t):
    flags, red = [], t
    if INJ.search(t): flags.append("prompt_injection")
    for k, p in PII.items():
        if re.search(p, red): flags.append("pii:" + k); red = re.sub(p, f"[{k.upper()}_REDACTED]", red)
    return {"flags": flags, "redacted": red, "blocked": "prompt_injection" in flags}
