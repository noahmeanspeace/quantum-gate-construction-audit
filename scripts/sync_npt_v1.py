"""Verify the frozen v1 inputs offline. --fetch-missing restores exact matches only."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen


def check_bytes(data, record, name):
    if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Frozen bytes differ for {name}")


def restore(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        staging.write_bytes(data)
        try:
            path.hardlink_to(staging)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Concurrent restore differs for {path.name}")
    finally:
        staging.unlink(missing_ok=True)


def verify(inputs, fetch_missing=False):
    records = json.loads((inputs / "npt_v1_manifest.json").read_text())["files"]
    for name, record in records.items():
        if "url" not in record:
            continue
        path = inputs / name
        if not path.exists() and fetch_missing:
            try:
                response = urlopen(record["url"], timeout=40)
            except HTTPError as error:
                response = error
            with response:
                if response.status != record["http_status"]:
                    raise ValueError(f"{name}: HTTP {response.status}")
                data = response.read()
            check_bytes(data, record, name)
            restore(path, data)
        check_bytes(path.read_bytes(), record, name)

    members = {r["archive_member"]: name for name, r in records.items() if "archive_member" in r}
    with tarfile.open(inputs / "npt_v1_source.tar.gz", "r:gz") as archive:
        if sorted(archive.getnames()) != sorted(members):
            raise ValueError("Archive inventory differs")
        for member, name in members.items():
            data = archive.extractfile(member).read()
            check_bytes(data, records[name], name)
            path = inputs / name
            if not path.exists() and fetch_missing:
                restore(path, data)
            if path.read_bytes() != data:
                raise ValueError(f"Extracted copy differs for {name}")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    count = verify(Path(__file__).resolve().parents[1] / "inputs", args.fetch_missing)
    print(f"Verified {count} frozen inputs including every archive member.")
