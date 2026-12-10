"""Restore the immutable catalog pins and related arXiv source bundles (public reads)."""
from __future__ import annotations

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
CAT = INPUT / "catalog"
PINS = {
    "revised": ("mathcommunity/oai-math-revised", "967c0311a4087b8be7e6f643e00b6b682dd21648"),
    "upstream": ("openai/math", "3344da59991ed94f9ba711217b29c1d760badfa6"),
}
RELATED = ("2512.21848v2", "2607.21265v1", "2611.30969v1", "2611.34921v1",
           "2001.03514v2", "quant-ph/0703018v2")


def check_head(repo, pin):
    url = f"https://github.com/{repo}.git"
    try:
        proc = subprocess.run(["git", "-c", "credential.helper=", "ls-remote", "--symref", url, "HEAD"],
                              capture_output=True, text=True, timeout=25, check=True,
                              env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        rows = [line.split("\t")[0] for line in proc.stdout.splitlines() if line.endswith("\tHEAD")]
        oid, = (s for s in rows if len(s) == 40 and all(c in "0123456789abcdef" for c in s))
        return {"url": url, "pin": pin, "head": oid, "ref": next((s[5:] for s in rows if s.startswith("ref: ")), None),
                "status": "matches" if oid == pin else "newer_or_divergent_head", "checked_utc": datetime.now(timezone.utc).isoformat()}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"url": url, "pin": pin, "head": None, "status": "unavailable",
                "error": type(exc).__name__, "checked_utc": datetime.now(timezone.utc).isoformat()}


def db(name):
    return INPUT / f"catalog_{name}.git"


def git(name, *args, data=None):
    return subprocess.check_output(
        ["git", "--git-dir", str(db(name)), *args], input=data,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )


def blob_id(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def fetch(urls, expected=None):
    for url in urls:
        p = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "1", "--max-time", "120", url], capture_output=True)
        if p.returncode == 0 and (expected is None or blob_id(p.stdout) == expected):
            return p.stdout
    raise RuntimeError(f"Public read routes exhausted for {urls[0]}")


def download_blob(repo, pin, path, oid):
    encoded = quote(path)
    return fetch([f"https://raw.githubusercontent.com/{repo}/{pin}/{encoded}",
                  f"https://cdn.jsdelivr.net/gh/{repo}@{pin}/{encoded}",
                  f"https://github.com/{repo}/raw/{pin}/{encoded}"], oid)


def entries(name, pin):
    records = git(name, "ls-tree", "-rz", pin).split(b"\0")
    files = {}
    for record in filter(None, records):
        meta, path = record.split(b"\t", 1)
        _, kind, oid = meta.split()
        if kind == b"blob":
            files[path.decode()] = oid.decode()
    return files


def freeze_git(name, repo, pin):
    url = f"https://github.com/{repo}"
    if not db(name).exists():
        subprocess.run(["git", "init", "--bare", str(db(name))], check=True)
    try:
        git(name, "cat-file", "-e", pin + "^{commit}")
    except subprocess.CalledProcessError:
        try:
            git(name, "fetch", "--depth=1", "--no-tags", url + ".git", pin)
        except subprocess.CalledProcessError:
            # Recover Git metadata first, then restore missing public blobs by verified GET.
            git(name, "-c", "http.version=HTTP/1.1", "fetch", "--filter=blob:none",
                "--depth=1", "--no-tags", url, pin)
    git(name, "update-ref", "refs/heads/catalog-freeze", pin)
    if name == "upstream":
        # Shared objects remain local; both sibling directories travel together.
        (db(name) / "objects/info/alternates").write_bytes(b"../../catalog_revised.git/objects\n")
    files = entries(name, pin)
    missing = {line[1:].decode() for line in git(
        name, "rev-list", "--objects", "--no-object-names", "--missing=print", pin
    ).splitlines() if line.startswith(b"?")}
    paths = {oid: p for p, oid in files.items() if oid in missing}

    def restore(oid):
        data = download_blob(repo, pin, paths[oid], oid)
        if git(name, "hash-object", "-w", "--stdin", data=data).strip().decode() != oid:
            raise ValueError(f"Stored blob hash differs for {oid}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(restore, missing))
    unresolved = git(name, "rev-list", "--objects", "--missing=print", "--no-object-names", pin)
    if any(line.startswith(b"?") for line in unresolved.splitlines()):
        raise ValueError(f"Incomplete object graph for {name}")
    for source, suffix in [("CONTENTS.md", "CONTENTS.md"), ("lean/docs/272.md", "272.md")]:
        (CAT / f"{name}-{suffix}").write_bytes(git(name, "show", f"{pin}:{source}"))
    manifest = CAT / f"{name}-preprints.json"
    if not manifest.exists():
        tree_id = git(name, "rev-parse", f"{pin}:preprints").strip().decode()
        rows = []
        for line in git(name, "ls-tree", "-rzlt", tree_id).split(b"\0"):
            if line:
                meta, path = line.split(b"\t", 1)
                mode, kind, oid, size = meta.split()
                entry = {"mode": mode.decode(), "type": kind.decode(), "sha": oid.decode(), "path": path.decode()}
                if size != b"-":
                    entry["size"] = int(size)
                rows.append(entry)
        manifest.write_text(json.dumps({"sha": tree_id, "tree": rows, "truncated": False}), encoding="utf8")
    tree = json.loads(manifest.read_bytes())
    subtree = {p.removeprefix("preprints/"): oid for p, oid in files.items() if p.startswith("preprints/")}
    if tree["truncated"] or {v["path"]: v["sha"] for v in tree["tree"] if v["type"] == "blob"} != subtree:
        raise ValueError("Preprints listing disagrees with pinned Git tree")
    return {"url": url, "commit": pin, "commit_date": git(name, "show", "-s", "--format=%cI", pin).decode().strip(),
            "git_blob_paths": len(files), "preprint_blob_paths": len(subtree),
            "preprints_tree": tree["sha"], "missing_objects": 0, "mirror": db(name).relative_to(ROOT).as_posix()}


def freeze_related(version):
    directory = INPUT / "catalog_related"
    directory.mkdir(exist_ok=True)
    stem = version.replace("/", "_")
    bundle = directory / (stem + (".tex.gz" if version.startswith("quant-ph/") else ".tar.gz"))
    if not bundle.is_file():
        data = fetch([f"https://arxiv.org/src/{version}", f"https://export.arxiv.org/e-print/{version}"])
        bundle.write_bytes(data)
    if bundle.name.endswith(".tex.gz"):
        member = None   # Legacy arXiv returns one gzip-compressed TeX stream.
        body = gzip.decompress(bundle.read_bytes())
        if b"\\begin{document}" not in body:
            raise ValueError(f"Expected a TeX document in {version}")
    else:
        with tarfile.open(bundle) as archive:
            tex = [m for m in archive.getmembers() if m.isfile() and m.name.endswith(".tex")]
            if len(tex) != 1:
                raise ValueError(f"Review changed source packaging for {version}")
            member = tex[0].name
            body = archive.extractfile(tex[0]).read()
    target = directory / (stem + ".tex")
    target.write_bytes(body)
    return {"version": version, "url": f"https://arxiv.org/src/{version}",
            "archive_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(), "member": member,
            "tex_sha256": hashlib.sha256(body).hexdigest(), "file": target.relative_to(ROOT).as_posix()}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    CAT.mkdir(parents=True, exist_ok=True)
    sources = {k: freeze_git(k, *pin) for k, pin in PINS.items()}
    related = [freeze_related(v) for v in RELATED]
    for r in json.loads((ROOT / "docs/collision_local_reviews.json").read_bytes()):
        target = INPUT / "catalog_related" / r["file"]
        local = INPUT / "n3_gate" / r["file"]
        data = target.read_bytes() if target.exists() else local.read_bytes() if local.exists() else fetch([r["url"]])
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError(f"Supplemental source changed: {r['file']}")
        if not target.exists():
            target.write_bytes(data)
    for r in json.loads((ROOT / "docs/collision_steering_reviews.json").read_bytes()):
        name = r["id"] + ".pdf"
        target = INPUT / "catalog_related" / name
        local = INPUT / "steering_gate" / name
        data = target.read_bytes() if target.exists() else local.read_bytes() if local.exists() else fetch([r["url"]])
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError(f"Steering PDF digest differs: {name}")
        if not target.exists():
            target.write_bytes(data)
    path = CAT / "freeze.json"
    old = json.loads(path.read_bytes()) if path.exists() else {}
    if any(r not in related for r in old.get("related", [])):
        raise ValueError("Related-source bytes differ from previous freeze")
    payload = {"first_verified_utc": old.get("first_verified_utc") or datetime.now(timezone.utc).isoformat(),
               "sources": sources, "related": related}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    heads = {k: check_head(*v) for k, v in PINS.items()}
    (CAT / "head_check.json").write_text(json.dumps(heads, indent=2) + "\n", encoding="utf8")
    print(json.dumps(payload["sources"], indent=2))


if __name__ == "__main__":
    main()
