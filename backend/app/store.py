import sqlite3, json, os, time
def _c():
    c = sqlite3.connect(os.environ.get("NEUROROUTE_DB", "neuroroute.db"))
    c.execute("CREATE TABLE IF NOT EXISTS executions(id TEXT PRIMARY KEY, ts REAL, body TEXT, feedback INTEGER)"); return c
def save(rec):
    with _c() as c: c.execute("INSERT INTO executions VALUES(?,?,?,NULL)", (rec["id"], time.time(), json.dumps(rec)))
def get(i):
    with _c() as c: r = c.execute("SELECT body FROM executions WHERE id=?", (i,)).fetchone()
    return json.loads(r[0]) if r else None
def recent(n=50):
    with _c() as c: return [json.loads(r[0]) for r in c.execute("SELECT body FROM executions ORDER BY ts DESC LIMIT ?", (n,))]
def set_feedback(i, v):
    with _c() as c: return c.execute("UPDATE executions SET feedback=? WHERE id=?", (v, i)).rowcount
