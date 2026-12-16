"""Launch the local BERT service desk."""
import argparse
from pathlib import Path

from desk.app import create_app


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, default=5050)
    cli.add_argument("--csv", type=Path, help="Also train the comparison baselines on the project CSV")
    args = cli.parse_args()
    if args.csv:
        from hashlib import sha256
        from desk.fetch_data import DIGEST
        from desk.train import train
        if sha256(args.csv.read_bytes()).hexdigest() != DIGEST:
            cli.error("--csv expects the original project CSV for the comparison baselines.")
        train(args.csv)

    app = create_app()
    print(f"SQLite database: {app.config['DATABASE']}", flush=True)
    print(f"Ticket classifier: {app.jinja_env.globals['model_name']}", flush=True)
    app.run(host="127.0.0.1", port=args.port)
