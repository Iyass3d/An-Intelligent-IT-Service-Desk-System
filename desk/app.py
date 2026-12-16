from hashlib import sha256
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
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    path = Path(path or os.environ.get("DESK_DB", ROOT / "runtime" / "tickets.sqlite"))
    path.parent.mkdir(exist_ok=True, parents=True)
    initialize(path)
    app.config["DATABASE"] = path.resolve()
    model = model or active()
    threadpool_limits(limits=2)
    app.jinja_env.globals.update(labels=LABELS, routes=ROUTES, model_name=model.name)

    @app.get("/")
    def queue():
        page = max(1, request.args.get("page", 1, type=int))
        term = request.args.get("q", "").strip()[:150]
        category = request.args.get("category", "")
        sql = " FROM ticket WHERE (instr(lower(title),lower(?))>0 OR cast(id AS text)=?) AND (?='' OR category=?)"
        filters = (term, term.lstrip("#"), category, category)
        with connect(path) as db:
            count = db.execute("SELECT count(*)" + sql, filters).fetchone()[0]
            pages = max(1, (count + 19) // 20)
            page = min(page, pages)
            rows = db.execute(
                "SELECT *" + sql + " ORDER BY id DESC LIMIT 20 OFFSET ?",
                (*filters, (page - 1) * 20),
            ).fetchall()
        return render_template(
            "queue.html",
            rows=rows,
            term=term,
            category=category,
            page=page,
            pages=pages,
            count=count,
        )

    @app.route("/new", methods=["GET", "POST"])
    def new():
        key = request.form.get("key") or uuid4().hex
        if request.method == "GET":
            return render_template("new.html", key=key)
        title = request.form.get("title", "").strip()
        description = request.form.get("description", "").strip()
        text = title + " " + description
        valid_length = 0 < len(title) <= 150 and 0 < len(description) <= 3000
        if not valid_length or len(key) > 64 or not any(letter.isalpha() for letter in text):
            return (
                render_template(
                    "new.html", key=key, error="Enter a title and description with readable text."
                ),
                400,
            )
        with connect(path) as db:
            existing = db.execute("SELECT id FROM ticket WHERE request_key=?", (key,)).fetchone()
        if existing:
            return redirect(url_for("detail", tid=existing[0]), 303)
        # Predict a category from the title and description together.
        start = perf_counter()
        scores = model.scores([text])[0]
        category_index = int(scores.argmax())
        classification_ms = (perf_counter() - start) * 1000
        # Keep the prediction available for review if LIME fails.
        start = perf_counter()
        payload, error = None, None
        try:
            payload = json.dumps(explain(model, text, category_index))
        except Exception as exc:
            app.logger.exception("Explanation failed for request %s", key)
            error = "Explanation unavailable (" + type(exc).__name__ + ")."
        explanation_ms = (perf_counter() - start) * 1000
        with connect(path) as db:
            tid = submit(
                db,
                key=key,
                title=title,
                description=description,
                model=model.name,
                category=LABELS[category_index],
                score=float(scores[category_index]),
                score_type="SVM margin" if model.margin else "probability",
                elapsed=classification_ms,
                explanation=payload,
                error=error,
                xms=explanation_ms,
            )
        return redirect(url_for("detail", tid=tid), 303)

    @app.get("/tickets/<int:tid>")
    def detail(tid, error=None, status=200):
        with connect(path) as db:
            t = db.execute("SELECT * FROM ticket WHERE id=?", (tid,)).fetchone()
            if not t:
                abort(404)
            p = db.execute(
                "SELECT * FROM prediction WHERE id=?", (t["primary_prediction"],)
            ).fetchone()
            e = db.execute("SELECT * FROM explanation WHERE prediction_id=?", (p["id"],)).fetchone()
            history = db.execute(
                "SELECT o.*,a.name FROM override o JOIN agent a ON a.id=o.agent_id WHERE prediction_id=? ORDER BY o.id",
                (p["id"],),
            ).fetchall()
        return (
            render_template(
                "detail.html",
                t=t,
                p=p,
                e=e,
                x=json.loads(e["payload"]) if e["payload"] else None,
                history=history,
                error=error,
            ),
            status,
        )

    @app.post("/tickets/<int:tid>/review")
    def review(tid):
        category = request.form.get("category", "")
        team = request.form.get("team", "") or ROUTES.get(category)
        name = request.form.get("agent", "").strip()
        reason = request.form.get("reason", "").strip()
        if (
            category not in ROUTES
            or team not in ROUTES.values()
            or not 0 < len(name) <= 80
            or not 0 < len(reason) <= 800
        ):
            return detail(tid, "Choose a valid assignment and enter your name and reason.", 400)
        try:
            with connect(path) as db:
                correct(
                    db,
                    tid,
                    request.form.get("revision", -1, type=int),
                    category,
                    team,
                    name,
                    reason,
                )
        except ValueError as exc:
            return detail(tid, str(exc), 409)
        except LookupError:
            abort(404)
        return redirect(url_for("detail", tid=tid), 303)

    @app.get("/evaluation")
    def evaluation():
        reports = getattr(model, "report_directory", REPORT)
        benchmark = json.loads((reports / "benchmark.json").read_text())
        models = benchmark["models"]
        manifest = reports / "splits.csv.gz"
        split_id = sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None

        default_family = benchmark.get("selected", next(iter(models)))
        bert_file = reports / "bert.json"
        if bert_file.is_file():
            bert = json.loads(bert_file.read_text())
            dataset = json.loads((reports / "dataset.json").read_text())
            if (
                split_id
                and bert.get("split_sha256") == split_id
                and bert.get("source_sha256") == dataset["sha256"]
            ):
                models[bert["name"]] = bert["result"]
                if bert["name"].split(" · ", 1)[0] == getattr(model, "architecture", None):
                    default_family = bert["name"]

        family = request.args.get("family") or default_family
        if family not in models:
            abort(404)

        model_file = models[family].get("file", "bert")
        operations_file = reports / f"operations-{Path(model_file).stem}.json"
        if not operations_file.is_file():
            operations_file = reports / "operations.json"  # Earlier releases stored one run.
        operations = None
        if operations_file.is_file():
            saved = json.loads(operations_file.read_text())
            if saved.get("model") == family and saved.get("split_sha256", split_id) == split_id:
                operations = saved
        return render_template(
            "evaluation.html", models=models, family=family, result=models[family], ops=operations
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5050)
