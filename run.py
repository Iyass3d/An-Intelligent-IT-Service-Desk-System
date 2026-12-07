"""Start the local project. Build missing classical artifacts from the verified CSV."""
import argparse
from pathlib import Path
from desk.config import ART,REPORT
from desk.fetch_data import fetch,DIGEST
from hashlib import sha256
from desk.train import train
from desk.app import create_app

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--csv",type=Path,help="Original project CSV for initial training")
    cli.add_argument("--port",type=int,default=5050)
    args=cli.parse_args()
    if not all(p.is_file() for p in (ART/"svm.joblib",ART/"nb.joblib",REPORT/"benchmark.json",REPORT/"dataset.json",REPORT/"splits.csv.gz")):
        path=args.csv or fetch()
        if sha256(path.read_bytes()).hexdigest()!=DIGEST:
            raise SystemExit("Select the original project CSV or run train.py to benchmark a different version.")
        train(path)
    app = create_app()
    print(f"SQLite database: {app.config['DATABASE']}", flush=True)
    app.run(host="127.0.0.1", port=args.port)
