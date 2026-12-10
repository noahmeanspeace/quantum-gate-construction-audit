"""Materialize pinned TeX for line-by-line review of every screened manuscript."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collision_scan import CAT, RESULTS, git_read, json_write


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    hits = json.loads((output / "collision_screen.json").read_bytes())
    freeze = json.loads((CAT / "freeze.json").read_bytes())
    directory = CAT / "review_text"
    directory.mkdir(exist_ok=True)
    index = {}
    for name, src in freeze["sources"].items():
        slugs = {h["directory"] for h in hits if h["source"] == name}
        docs = {}
        tree = json.loads((CAT / f"{name}-preprints.json").read_bytes())["tree"]
        for e in tree:
            if e["type"] != "blob" or not e["path"].endswith(".tex"):
                continue
            slug, path = e["path"].split("/", 1)
            if slug not in slugs:
                continue
            oid = e["sha"]
            target = directory / (oid + ".tex")
            if not target.exists():
                target.write_bytes(git_read(src["mirror"], "cat-file", "blob", oid))
            docs.setdefault(slug, {})[path] = oid
        index[name] = docs
    json_write(CAT / "review_index.json", index)


if __name__ == "__main__":
    main()
