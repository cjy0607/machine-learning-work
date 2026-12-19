"""Download the OpenML creditcard ARFF file used in the experiments."""
from __future__ import annotations
import hashlib
import os
import urllib.request

URL = "https://api.openml.org/data/v1/download/1673544/creditcard.arff"
TARGET = "data/creditcard.arff"
EXPECTED_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs("data", exist_ok=True)
    if os.path.exists(TARGET) and md5(TARGET) == EXPECTED_MD5:
        print("already downloaded and checksum verified:", TARGET)
        return
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(TARGET, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    got = md5(TARGET)
    print("downloaded", TARGET, "md5", got)
    if got != EXPECTED_MD5:
        raise SystemExit("checksum mismatch; please re-download")


if __name__ == "__main__":
    main()
