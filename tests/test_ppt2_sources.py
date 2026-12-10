import json
from pathlib import Path
import re

from scripts.sync_ppt2_family272 import BASE, PAPER, REV, UP, verify


def test_both_frozen_trees_and_paper_inventory():
    m = verify()
    mirror = m["manuscript_trees"][REV[0]]
    primary = m["manuscript_trees"][UP[0]]
    assert set(mirror.items()) - set(primary.items()) == {
        ("community/AGENT_NOTES.md", mirror["community/AGENT_NOTES.md"])}
    assert primary.items() <= mirror.items()
    assert len(primary) == 22
    assert {Path(p).suffix for p in primary} == {".pdf", ".tex", ".md", ".py", ".txt", ".json"}
    catalog = (BASE / "overview.tex").read_text(encoding="utf8")
    entry = next(line for line in catalog.splitlines() if line.startswith(r"\resultentry{272}"))
    assert re.findall(r"preprints/[^}]+\.pdf", entry) == [PAPER + "/paper.pdf"]
    assert (BASE / "preprint/paper.pdf").read_bytes().startswith(b"%PDF")
    assert "github.com/openai/math" in (BASE / "openai_release.html").read_text(encoding="utf8")


def test_formal_scope_and_release_imports():
    scope = (BASE / "lean/docs/272.md").read_text(encoding="utf8")
    assert "zero-distillable-secret-key statement is outside" in scope
    for challenge, name in [("Pair", "main_pair"), ("Channel", "exists_channel_fin21")]:
        path = BASE / "lean/ComparatorChallenges" / ("DimensionTen" + challenge)
        rule = json.loads(path.with_suffix(".json").read_text())
        assert rule["theorem_names"] == ["OAI.DimensionTen." + name]
        module = BASE / "lean" / (rule["solution_module"].replace(".", "/") + ".lean")
        for source in (path.with_suffix(".lean"), module):
            assert "theorem " + name + " :" in source.read_text(encoding="utf8")
        assert rule["permitted_axioms"] == ["propext", "Quot.sound", "Classical.choice"]
    files = list((BASE / "lean/OAI").rglob("*.lean"))
    assert len(files) > 100
    for path in files:
        source = path.read_text(encoding="utf8")
        for mod in re.findall(r"^\s*(?:(?:meta|public|private)\s+)*import\s+(OAI\.[\w.]+)", source, re.M):
            assert (BASE / "lean" / (mod.replace(".", "/") + ".lean")).exists()
        assert not re.search(r"^\s*(sorry\b|admit\b|axiom\s)", source, re.M)
