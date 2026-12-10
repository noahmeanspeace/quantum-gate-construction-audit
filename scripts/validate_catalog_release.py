"""Record local workflow and shared-suite results against the published adjudications."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = ROOT / "results"
    release = (results / "collision_release.json").read_bytes()
    ledger = (results / "collision_hits.json").read_bytes()
    tests = []
    for scope, files in [
        ("workflow_A", ["tests/test_collision_report.py", "tests/test_collision_scan.py", "tests/test_steering_gate.py"]),
        ("shared_suite", []),
    ]:
        cmd = [sys.executable, "-m", "pytest", "-q", *files]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        tests.append({"scope": scope, "command": cmd, "stdout": proc.stdout,
                      "stderr": proc.stderr, "exit_code": proc.returncode})
        print(proc.stdout, end="", flush=True)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, flush=True)
    if (results / "collision_release.json").read_bytes() != release:
        raise ValueError("Release changed during testing")
    validation = {"checked_utc": datetime.now(timezone.utc).isoformat(),
                  "release_sha256": hashlib.sha256(release).hexdigest(),
                  "hit_ledger_sha256": hashlib.sha256(ledger).hexdigest(), "tests": tests}
    path = results / "collision_validation.json"
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(validation, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    temp.replace(path)
    return int(any(r["exit_code"] for r in tests))


if __name__ == "__main__":
    sys.exit(main())
