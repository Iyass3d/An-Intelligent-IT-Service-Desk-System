"""Download the public source used in the report and verify the project CSV."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

NAME="all_tickets_processed_improved_v3.csv"
DIGEST="044fdace33fa564e1e60453f2941dafc95539c99878b0d32746950394b9dd4d4"
URL="https://www.kaggle.com/api/v1/datasets/download/adisongoh/it-service-ticket-classification-dataset"


MIRROR="https://raw.githubusercontent.com/julianealves/service-ticket-classification/9026946f5b6d4547c41b9ecc200c08197f75d118/Data/all_tickets_processed_improved_v3.csv"


def download():
    try:
        with urlopen(Request(URL,headers={"User-Agent":"ITServiceDesk/1.0"}),timeout=90) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                matching=[n for n in archive.namelist() if Path(n).name==NAME]
                if len(matching)==1:
                    payload=archive.read(matching[0])
                    if sha256(payload).hexdigest()==DIGEST:
                        return payload
    except (URLError,BadZipFile,TimeoutError):
        pass
    with urlopen(MIRROR,timeout=90) as response:
        raw=response.read()
    # Some Git mirrors normalize Windows line endings when checking in CSVs.
    candidates=(raw,raw.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n"))
    for payload in candidates:
        if sha256(payload).hexdigest()==DIGEST:
            return payload
    raise ValueError("Neither source matched the project CSV checksum. Supply the original file.")


def fetch():
    out=Path("data")/NAME
    if out.exists():
        if sha256(out.read_bytes()).hexdigest()!=DIGEST:
            raise ValueError("Existing CSV has a different SHA-256. Verify its source before training.")
        return out
    payload=download()
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(payload)
    return out

if __name__=="__main__":
    print(fetch())
