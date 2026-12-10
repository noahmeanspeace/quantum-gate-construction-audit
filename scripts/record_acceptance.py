"""After scientific review, run the shared tests and seal the local T02 brief."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile


def replace_json(path, value, byte_limit=None):
    encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    if byte_limit is not None and len(encoded) >= byte_limit:
        raise ValueError(f"{path.name} is {len(encoded)} bytes")
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as outfile:
        temporary = Path(outfile.name)
        try:
            outfile.write(encoded)
            outfile.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return len(encoded)


def main():
    root = Path(__file__).resolve().parents[1]
    catalog = json.loads((root / "results/collision_hits.json").read_bytes())
    grades = {topic: record["grade"] for topic, record in catalog["candidate_summary"].items()}
    collisions = {key for key, grade in grades.items() if grade == "COLLISION"}
    if collisions != {"#1", "#3"} or grades["N10"] != "PARTIAL":
        raise ValueError("Review the brief against the current collision ledger")
    count = len(catalog["hits"])
    verdict = (root / "results/AUDIT_VERDICT.md").read_text(encoding="utf8")
    if f"**{count} 条**" not in verdict:
        raise ValueError("The review count in the main verdict is stale")
    names = {"解析已证": "proved", "严格计算认证": "certified", "数值支持": "numerical",
             "猜想": "conjecture", "已否定": "refuted"}
    ledger = (root / "docs/derivation.md").read_text(encoding="utf8")
    rows = re.findall(r"(?m)^\| ([ABC]\d+) \| \[([^\]]+)\] \|", ledger)
    if not rows or len(rows) != len({k for k, _ in rows}):
        raise ValueError("Claim IDs are absent or duplicated")
    counts = Counter(names[label] for _, label in rows)
    outputs = [
        "results/AUDIT_VERDICT.md", "results/collision_report.md", "results/collision_hits.json",
        "results/npt_b_report.md", "results/ppt2_verdict.md", "results/ppt2_family272.json", "docs/channel_normalization.md",
        "docs/lean_replay_family272.md", "results/manuscript.pdf"
    ]
    evidence = dict.fromkeys(outputs + [
        "docs/manuscript.tex", "docs/model_audit.md", "docs/issues.md", "docs/derivation.md",
        "results/npt_b_evidence.json", "results/npt_projection_search.csv",
        "results/ppt2_versions.json", "results/channel_normalization.json",
        "results/lean_replay/sidecar-final/Pair-verify.log",
        "results/lean_replay/sidecar-final/Channel-verify.log",
    ])
    for path in evidence:
        evidence[path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
    cmd = [sys.executable, "-m", "pytest", "-q"]
    test = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    print(test.stdout, end="")
    if test.stderr:
        print(test.stderr, file=sys.stderr, end="")
    test.check_returncode()
    if not re.search(r"(?m)^\d+ passed in ", test.stdout):
        raise ValueError("Could not confirm the final pytest count")
    record = {"completed_utc": datetime.now(timezone.utc).isoformat(),
              "command": cmd, "cwd": str(root), "exit": test.returncode,
              "pytest_output": test.stdout, "reviews": count, "grades": grades,
              "claim_statuses": counts, "sha256": evidence}
    replace_json(root / "results/acceptance.json", record)
    coverage = "、".join(f"{item['effective_fulltext']}/{item['directories']}"
                        for item in catalog["catalog"].values())
    brief = {
        "task_id": "T02", "subdir": root.name, "status": "ok", "pytest_passed": True,
        "key_findings": [
            f"两库有效全文各为{coverage}，{count}条来源与命题比对。#1、#3移出原创首证主槽。",
            "NPT 三矩阵秩4096、4032、4096，无负特征值。核残差262144项全零，任意拷贝蕴涵逐步复核。",
            "十维原双映射不保迹，迹一输入给7776和0。另构造保迹十维双信道。二十一维平方非EB，原协议内密钥误差至少1/5（未折半）。"
        ],
        "claim_statuses": {key: counts[key] for key in names.values()},
        "key_outputs": [f"{root.name}/{path}" for path in outputs],
        "warnings": ["N7 缺可比对的命题，暂缓主槽。两项期刊背景材料缺版本全文。",
                     "零密钥的一般协议量词未获两项登记 Comparator 的形式化覆盖。"],
    }
    target = root.parent / "_reports" / "T02_report.json"
    target.parent.mkdir(exist_ok=True)
    size = replace_json(target, brief, 2048)
    print(f"{target} ({size} bytes)")


if __name__ == "__main__":
    main()

