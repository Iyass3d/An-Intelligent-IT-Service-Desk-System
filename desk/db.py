import sqlite3
from contextlib import closing,contextmanager
from datetime import datetime,timezone
from .config import ROUTES


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path):
    with closing(sqlite3.connect(path, timeout=20)) as db:
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            yield db


def initialize(path):
    with connect(path) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS team (name TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS category (name TEXT PRIMARY KEY, mapped_team TEXT REFERENCES team NOT NULL);
        CREATE TABLE IF NOT EXISTS agent (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, role TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS ticket (id INTEGER PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
          title TEXT NOT NULL, description TEXT NOT NULL, created TEXT NOT NULL, category TEXT REFERENCES category NOT NULL,
          team TEXT REFERENCES team NOT NULL, revision INTEGER NOT NULL DEFAULT 0, primary_prediction INTEGER REFERENCES prediction);
        CREATE TABLE IF NOT EXISTS prediction (id INTEGER PRIMARY KEY, ticket_id INTEGER REFERENCES ticket NOT NULL,
          model TEXT NOT NULL, category TEXT REFERENCES category NOT NULL, team TEXT REFERENCES team NOT NULL,
          score REAL NOT NULL, score_type TEXT NOT NULL, created TEXT NOT NULL, ms REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS explanation (prediction_id INTEGER PRIMARY KEY REFERENCES prediction,
          method TEXT NOT NULL, payload TEXT, error TEXT, ms REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS override (id INTEGER PRIMARY KEY, prediction_id INTEGER REFERENCES prediction NOT NULL,
          agent_id INTEGER REFERENCES agent NOT NULL, at TEXT NOT NULL, reason TEXT NOT NULL,
          old_category TEXT REFERENCES category, old_team TEXT REFERENCES team,
          new_category TEXT REFERENCES category, new_team TEXT REFERENCES team);
        """)
        db.executemany("INSERT OR IGNORE INTO team VALUES(?)",[(t,) for t in ROUTES.values()])
        db.executemany("INSERT INTO category VALUES(?,?) ON CONFLICT(name) DO UPDATE SET mapped_team=excluded.mapped_team",ROUTES.items())


def submit(db,key,title,description,model,category,score,score_type,elapsed,explanation,error,xms):
    db.execute("BEGIN IMMEDIATE")
    existing=db.execute("SELECT id FROM ticket WHERE request_key=?",(key,)).fetchone()
    if existing:
        return existing[0]
    team,at=ROUTES[category],now()
    tid=db.execute("INSERT INTO ticket(request_key,title,description,created,category,team) VALUES(?,?,?,?,?,?)",
                   (key,title,description,at,category,team)).lastrowid
    pid=db.execute("INSERT INTO prediction(ticket_id,model,category,team,score,score_type,created,ms) VALUES(?,?,?,?,?,?,?,?)",
                   (tid,model,category,team,score,score_type,at,elapsed)).lastrowid
    db.execute("INSERT INTO explanation VALUES(?,?,?,?,?)",(pid,"LIME",explanation,error,xms))
    db.execute("UPDATE ticket SET primary_prediction=? WHERE id=?",(pid,tid))
    return tid


def correct(db,tid,revision,category,team,name,reason):
    db.execute("BEGIN IMMEDIATE")
    t=db.execute("SELECT * FROM ticket WHERE id=?",(tid,)).fetchone()
    if not t:
        raise LookupError("Missing ticket")
    if revision!=t["revision"]:
        raise ValueError("Another review updated this ticket. Reload to see the current assignment.")
    if (category,team)==(t["category"],t["team"]):
        raise ValueError("Select a different assignment.")
    db.execute("INSERT OR IGNORE INTO agent(name,role) VALUES(?,'Support agent')",(name,))
    aid=db.execute("SELECT id FROM agent WHERE name=?",(name,)).fetchone()[0]
    db.execute("INSERT INTO override(prediction_id,agent_id,at,reason,old_category,old_team,new_category,new_team) VALUES(?,?,?,?,?,?,?,?)",
               (t["primary_prediction"],aid,now(),reason,t["category"],t["team"],category,team))
    db.execute("UPDATE ticket SET revision=revision+1,category=?,team=? WHERE id=?",(category,team,tid))
