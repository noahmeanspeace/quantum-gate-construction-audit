"""Freeze the public release at two immutable revisions, or verify it offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen


BASE = Path(__file__).resolve().parents[1] / "inputs" / "family272"
PAPER = "preprints/Entanglement-with-zero-distillable-secret-key-in-local-dimension-ten-September-27-2026"
UP = ("openai/math", "3344da59991ed94f9ba711217b29c1d760badfa6")
REV = ("mathcommunity/oai-math-revised", "967c0311a4087b8be7e6f643e00b6b682dd21648")
SITE = "https://openai.com/index/sharing-ai-progress-in-mathematics/"
# Extra solution sources outside the two selected comparator import closures.
KEY_SOURCES = {
    "DimensionTen/FiniteReadout": "4dec388682d0a3bd4ed4a613ae1b883169404cc9",
    "DimensionTen/StateDensity": "72feb258ae76317d29924ae88b8aa2e923dc41f5",
    "DimensionTen/StateKey": "f3b41f4d06efdf444803b37c4ad99c98d0318040",
    "SecretKey/ChoiTransfer": "c5957f97f6599ac08c68ef874ea57856d31129f2",
    "SecretKey/ChoiTransferProof": "23e48a4e55e4301bf48b972249a436090a73ffd4",
    "SecretKey/DimensionTen": "b4854ea09005e8e2a1b60b5b3592597a97e6cb71",
    "SecretKey/DimensionTenModel": "d4199617303ce15359b8423cbe52362fa7cb3820",
}


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Python-urllib"}), timeout=45) as stream:
                return stream.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def tree(repo, path, recursive=False):
    name, commit = repo
    url = f"https://api.github.com/repos/{name}/git/trees/{commit}"
    if path:
        url += ":" + quote(path)
    obj = json.loads(fetch(url + ("?recursive=1" if recursive else "")))
    if obj["truncated"]:
        raise ValueError(f"Incomplete inventory of {path}")
    return {item["path"]: item["sha"] for item in obj["tree"] if item["type"] == "blob"}


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen input differs: {path}")
    else:
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)


def store_blob(job):
    repo, remote, local, git_hash = job
    url = f"https://raw.githubusercontent.com/{repo[0]}/{repo[1]}/{remote}"
    path = BASE / local
    data = path.read_bytes() if path.exists() else fetch(url)
    if blob(data) != git_hash:
        raise ValueError(f"Git blob mismatch: {local}")
    put(path, data)
    return local, {"url": url, "git_blob": git_hash, "sha256": digest(data), "bytes": len(data)}


def freeze_key_sources():
    supplement = BASE / "key_sources.json"
    if not supplement.exists():
        jobs = []
        for name, git_hash in KEY_SOURCES.items():
            path = f"lean/OAI/InformationTheory/{name}.lean"
            jobs.append((UP, path, path, git_hash))
        with ThreadPoolExecutor(max_workers=7) as pool:
            files = dict(pool.map(store_blob, jobs))
        put(supplement, (json.dumps(files, indent=2, sort_keys=True) + "\n").encode())


def verify():
    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
    extra = json.loads((BASE / "key_sources.json").read_text(encoding="utf8"))
    expected = {f"lean/OAI/InformationTheory/{n}.lean": h for n, h in KEY_SOURCES.items()}
    if {p: row["git_blob"] for p, row in extra.items()} != expected:
        raise ValueError("Additional key-source inventory mismatch")
    manifest["files"].update(extra)
    for local, row in manifest["files"].items():
        data = (BASE / local).read_bytes()
        if (digest(data), len(data)) != (row["sha256"], row["bytes"]):
            raise ValueError(local)
        if "git_blob" in row and blob(data) != row["git_blob"]:
            raise ValueError(local)
    for paths in manifest["manuscript_trees"].values():
        for path, git_hash in paths.items():
            if manifest["files"][path]["git_blob"] != git_hash:
                raise ValueError(path)
    return manifest


def freeze():
    freeze_key_sources()
    if (BASE / "manifest.json").exists():
        # Restore missing artifacts only when the exact frozen bytes are available.
        for index in ("manifest.json", "key_sources.json"):
            rows = json.loads((BASE / index).read_text(encoding="utf8"))
            for local, record in rows.get("files", rows).items():
                if not (BASE / local).exists():
                    data = fetch(record["url"])
                    if digest(data) != record["sha256"]:
                        raise ValueError(f"Remote bytes differ from the freeze: {local}")
                    put(BASE / local, data)
        return verify()
    jobs, trees = [], {}
    official = tree(UP, PAPER, True)
    for repo, inventory in [(UP, official), (REV, tree(REV, PAPER, True))]:
        paths = {}
        for path, git_hash in inventory.items():
            shared = repo == REV and official.get(path) == git_hash
            local = ("preprint/" if repo == UP or shared else "community/") + path
            paths[local] = git_hash
            if not shared:
                jobs.append((repo, PAPER + "/" + path, local, git_hash))
        trees[repo[0]] = paths

    for parent, names in [
        ("", ["CONTENTS.md", "overview.tex", "README.md", "LICENSE", "history.md"]),
        ("lean", ["README.md", "lake-manifest.json", "lakefile.lean", "lean-toolchain", "formalization.yaml"]),
        ("lean/docs", ["272.md"]),
        ("lean/ComparatorChallenges", ["README.md", "DimensionTenPair.lean", "DimensionTenChannel.lean",
                                      "DimensionTenPair.json", "DimensionTenChannel.json"]),
    ]:
        # lean/docs and ComparatorChallenges have more than 1,000 entries in some releases.
        entries = tree(UP, parent)
        for name in names:
            path = "/".join(filter(None, (parent, name)))
            jobs.append((UP, path, path, entries[name]))
    files = {}
    listings = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        files.update(pool.map(store_blob, jobs))
        needed = {"OAI.Analysis.Quantum.DimensionTen.Main", "OAI.Analysis.Quantum.DimensionTen.Channel"}
        while needed:
            pending = sorted("lean/" + mod.replace(".", "/") + ".lean" for mod in needed)
            parents = {p.rsplit("/", 1)[0] for p in pending} - listings.keys()
            listings.update(zip(sorted(parents), pool.map(lambda p: tree(UP, p), sorted(parents))))
            jobs = [(UP, p, p, listings[p.rsplit("/", 1)[0]][p.rsplit("/", 1)[1]]) for p in pending]
            files.update(pool.map(store_blob, jobs))
            needed = set()
            for p in pending:
                for line in (BASE / p).read_text(encoding="utf-8").splitlines():
                    if re.match(r"^\s*(?:(?:public|meta|private)\s+)*import\s+", line):
                        needed.update(re.findall(r"\bOAI\.[\w.]+", line.split("--")[0]))
            needed = {m for m in needed if "lean/" + m.replace(".", "/") + ".lean" not in files}

    path = BASE / "openai_release.html"
    site = path.read_bytes() if path.exists() else fetch(SITE)
    if b"github.com/openai/math" not in site or b"Sharing AI progress in mathematics" not in site:
        raise ValueError("Release page lacks the title or primary repository link")
    put(path, site)
    files[path.name] = {"url": SITE, "sha256": digest(site), "bytes": len(site)}
    result = {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "revisions": dict([UP, REV]),
              "manuscript_trees": trees, "files": files}
    put(BASE / "manifest.json", (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="read only local frozen files")
    manifest = verify() if parser.parse_args().verify else freeze()
    print(f"Verified {len(manifest['files'])} frozen files.")
