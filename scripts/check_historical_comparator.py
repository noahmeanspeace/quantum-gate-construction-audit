"""Compare the October community run with the November family-272 sources."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess


def freeze(root):
    branch = "967c0311a4087b8be7e6f643e00b6b682dd21648"
    store = root / "inputs/historical_comparator"
    store.mkdir(exist_ok=True)
    refs = ["docs/LEAN_CHECKS.md","checks/comparator-2026-10-26/results.tsv",
            "checks/comparator-2026-10-26/logs/DimensionTenPair.log",
            "checks/comparator-2026-10-26/logs/DimensionTenChannel.log"]
    for path in refs:
        raw = subprocess.check_output(["git","--git-dir",str(root/"inputs/catalog_revised.git"),
                                       "show",branch+":"+path])
        (store/Path(path).name).write_bytes(raw)
    targets = json.loads((root/"results/lean_replay/target-inputs.json").read_bytes())
    for name in ("lean-toolchain","lake-manifest.json","lakefile.lean"):
        raw = (root/"inputs/family272/lean"/name).read_bytes()
        targets[name] = {"git_blob":sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()}

    def check(item):
        path, record = item
        url = "https://raw.githubusercontent.com/openai/math/fd4aeeb/lean/"+path
        p = subprocess.run(["curl.exe","--fail","--silent","--show-error","--location","--retry","2",
                            "--max-time","35",url],capture_output=True)
        row = {"path":path,"november_blob":record["git_blob"],"october_url":url}
        if p.returncode:
            return row | {"read_error":p.stderr.decode(errors="replace")}
        h = sha1(b"blob "+str(len(p.stdout)).encode()+b"\0"+p.stdout).hexdigest()
        if h != record["git_blob"]:
            destination = store / "october" / path
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(p.stdout)
        return row | {"october_blob":h,"same":h==record["git_blob"]}

    with ThreadPoolExecutor(max_workers=8) as pool:
        items = list(pool.map(check, sorted(targets.items())))
    archived = {}
    for target in ("Pair","Channel"):
        raw = (store/("DimensionTen"+target+".log")).read_bytes()
        archived[target]={"sha256":sha256(raw).hexdigest(),
                          "contains_default_kernel_acceptance":b"Lean default kernel accepts the solution" in raw}
    return {"community_pin":branch,"historical_openai_short_revision":"fd4aeeb",
            "historical_log_scope":"community run, not this host",
            "logs":archived,"entries":items,"matching":sum(r.get("same",False) for r in items),
            "different":sum(r.get("same") is False for r in items),
            "unread":sum("read_error" in r for r in items)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = freeze(root)
    (root/"results/historical_comparator.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in data.items() if k!="entries"})
