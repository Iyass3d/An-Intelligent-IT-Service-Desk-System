import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from flask import Flask, abort, redirect, render_template, request, url_for
from threadpoolctl import threadpool_limits
from desk.config import ROOT, REPORT, LABELS, ROUTES
from desk.db import connect, initialize, submit, correct
from desk.explain import explain
from desk.model import active


def create_app(path=None, model=None):
    app=Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"]=64*1024
    path=Path(path or os.environ.get("DESK_DB",ROOT/"runtime"/"tickets.sqlite"))
    path.parent.mkdir(exist_ok=True,parents=True)
    initialize(path)
    model=model or active()
    threadpool_limits(limits=2)
    app.jinja_env.globals.update(labels=LABELS,routes=ROUTES,model_name=model.name)

    @app.get("/")
    def queue():
        page=max(1,request.args.get("page",1,type=int))
        term=request.args.get("q","").strip()[:150]
        category=request.args.get("category","")
        sql=" FROM ticket WHERE (instr(lower(title),lower(?))>0 OR cast(id AS text)=?) AND (?='' OR category=?)"
        filters=(term,term.lstrip("#"),category,category)
        with connect(path) as db:
            count=db.execute("SELECT count(*)"+sql,filters).fetchone()[0]
            pages=max(1,(count+19)//20)
            page=min(page,pages)
            rows=db.execute("SELECT *"+sql+" ORDER BY id DESC LIMIT 20 OFFSET ?",(*filters,(page-1)*20)).fetchall()
        return render_template("queue.html",rows=rows,term=term,category=category,page=page,pages=pages,count=count)

    @app.route("/new",methods=["GET","POST"])
    def new():
        key=request.form.get("key") or uuid4().hex
        if request.method=="GET":
            return render_template("new.html",key=key)
        title=request.form.get("title","").strip()
        desc=request.form.get("description","").strip()
        if not (0<len(title)<=150 and 0<len(desc)<=3000 and len(key)<=64 and any(c.isalpha() for c in title+desc)):
            return render_template("new.html",key=key,error="Enter a title and description with readable text."),400
        with connect(path) as db:
            existing=db.execute("SELECT id FROM ticket WHERE request_key=?",(key,)).fetchone()
        if existing:
            return redirect(url_for("detail",tid=existing[0]),303)
        text=title+" "+desc
        start=perf_counter()
        scores=model.scores([text])[0]
        i=int(scores.argmax())
        elapsed=(perf_counter()-start)*1000
        start=perf_counter()
        payload,error=None,None
        try:
            payload=json.dumps(explain(model,text,i))
        except Exception as exc:
            app.logger.exception("Explanation failed for request %s",key)
            error="Explanation unavailable ("+type(exc).__name__+")."
        xms=(perf_counter()-start)*1000
        with connect(path) as db:
            tid=submit(db,key,title,desc,model.name,LABELS[i],float(scores[i]),"SVM margin" if model.margin else "probability",
                       elapsed,payload,error,xms)
        return redirect(url_for("detail",tid=tid),303)

    @app.get("/tickets/<int:tid>")
    def detail(tid,error=None,status=200):
        with connect(path) as db:
            t=db.execute("SELECT * FROM ticket WHERE id=?",(tid,)).fetchone()
            if not t:
                abort(404)
            p=db.execute("SELECT * FROM prediction WHERE id=?",(t["primary_prediction"],)).fetchone()
            e=db.execute("SELECT * FROM explanation WHERE prediction_id=?",(p["id"],)).fetchone()
            history=db.execute("SELECT o.*,a.name FROM override o JOIN agent a ON a.id=o.agent_id WHERE prediction_id=? ORDER BY o.id",(p["id"],)).fetchall()
        return render_template("detail.html",t=t,p=p,e=e,x=json.loads(e["payload"]) if e["payload"] else None,
                               history=history,error=error),status

    @app.post("/tickets/<int:tid>/review")
    def review(tid):
        cat=request.form.get("category","")
        team=request.form.get("team","") or ROUTES.get(cat)
        name=request.form.get("agent","").strip()
        reason=request.form.get("reason","").strip()
        if cat not in ROUTES or team not in ROUTES.values() or not 0<len(name)<=80 or not 0<len(reason)<=800:
            return detail(tid,"Choose a valid assignment and enter your name and reason.",400)
        try:
            with connect(path) as db:
                correct(db,tid,request.form.get("revision",-1,type=int),cat,team,name,reason)
        except ValueError as exc:
            return detail(tid,str(exc),409)
        except LookupError:
            abort(404)
        return redirect(url_for("detail",tid=tid),303)

    @app.get("/evaluation")
    def evaluation():
        results=json.loads((REPORT/"benchmark.json").read_text())["models"]
        if (REPORT/"bert.json").exists():
            extra=json.loads((REPORT/"bert.json").read_text())
            audit=json.loads((REPORT/"dataset.json").read_text())
            if extra["source_sha256"]==audit["sha256"]:
                results[extra["name"]]=extra["result"]
        family=request.args.get("family") or next(iter(results))
        if family not in results:
            abort(404)
        operations=REPORT/"operations.json"
        ops=json.loads(operations.read_text()) if operations.exists() else None
        return render_template("evaluation.html",models=results,family=family,result=results[family],ops=ops)
    return app


if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=5050)
