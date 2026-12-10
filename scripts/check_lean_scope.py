"""Locate even commented occurrences of trust-sensitive tokens in frozen Lean files."""
from pathlib import Path
import json
import re


def inventory(lean):
    pattern = re.compile(r"\b(?:sorry|sorryAx|admit|axiom|axioms|native_decide|ofReduceBool|ofReduceNat|implemented_by|extern|unsafe)\b")
    entries = []
    tally = {}
    for path in sorted(lean.rglob("*.lean")):
        rel = path.relative_to(lean)
        group = "solution" if rel.parts[0] == "OAI" else "challenge" if rel.parts[0] == "ComparatorChallenges" else "build"
        tally[group] = tally.get(group,0)+1
        for num, line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
            entries.extend({"group":group, "file":rel.as_posix(), "line":num,
                            "token":m.group(), "text":line.strip()} for m in pattern.finditer(line))
    return {"scope":"Frozen family272/lean source subset; includes comments; dependency kernel audit separate",
            "files":tally, "tokens":pattern.pattern, "occurrences":entries}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = inventory(root / "inputs/family272/lean")
    (root / "results/lean_source_tokens.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(data["files"],len(data["occurrences"]))
