from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
REPORT = ROOT / "reports"
SEED = 42
ROUTES = {
    "Access": "Identity & Access", "Administrative rights": "Endpoint Administration",
    "HR Support": "HR Systems", "Hardware": "Workplace Hardware",
    "Internal Project": "Project Services", "Miscellaneous": "Service Desk Triage",
    "Purchase": "IT Procurement", "Storage": "Storage Operations",
}
LABELS = sorted(ROUTES)
