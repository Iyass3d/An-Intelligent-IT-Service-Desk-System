"""Download the public source used in the report and verify the project CSV."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

NAME="all_tickets_processed_improved_v3.csv"
DIGEST="044fdace33fa564e1e60453f2941dafc95539c99878b0d32746950394b9dd4d4"
URL="https://api.kaggle.com/api/v1/datasets/download/adisongoh/it-service-ticket-classification-dataset"


def fetch():
    out=Path("data")/NAME
    if out.exists():
        if sha256(out.read_bytes()).hexdigest()!=DIGEST:
            raise ValueError("Existing CSV has a different SHA-256. Verify its source before training.")
        return out
    with urlopen(Request(URL,headers={"User-Agent":"ITServiceDesk/1.0"}),timeout=120) as response:
        archive=ZipFile(BytesIO(response.read()))
    with archive:
        names=[n for n in archive.namelist() if Path(n).name==NAME]
        if len(names)!=1:
            raise ValueError("The public archive changed. Use the original project CSV.")
        payload=archive.read(names[0])
    if sha256(payload).hexdigest()!=DIGEST:
        raise ValueError("Downloaded CSV differs from the project version.")
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(payload)
    return out

if __name__=="__main__":
    print(fetch())
