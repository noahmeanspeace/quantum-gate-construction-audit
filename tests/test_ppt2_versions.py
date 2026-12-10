import json

from scripts.ppt2_versions import BUILD, ENTANGLEMENT, FAMILY, LOGS, PAPER, ROOT, version_audit
from scripts.sync_ppt2_family272 import REV, UP


def test_history_and_scoped_attachments_resolve_offline():
    actual = version_audit()
    recorded = json.loads((ROOT/"results/ppt2_versions.json").read_text(encoding="utf8"))
    assert actual == recorded
    assert actual["paper_pdf"] == {"pages": 53, "embedded_files": [],
                                   "theorems_on_page_2": ["Theorem 1.1", "Theorem 1.2", "Theorem 1.3"]}
    repos = actual["repositories"]
    upstream, mirror = repos[UP[0]], repos[REV[0]]
    assert len(upstream["family_snapshots"]) == 1
    original, = upstream["family_snapshots"]
    assert all(original[p] for p in FAMILY if p not in LOGS)
    assert all(original[p] is None for p in LOGS)
    assert len(upstream["tree_contents"][original[PAPER]]) == 22
    assert len(upstream["tree_contents"][original[ENTANGLEMENT]]) == 151
    assert len(mirror["family_snapshots"]) == 4
    for name, pin in (UP, REV):
        repo = repos[name]
        assert repo["revisions"][-1]["commit"] == pin
        assert actual["history_observation"]["public_heads"][name] == pin
        assert all(c["paper_paths"] == [PAPER+"/paper.pdf"] for c in repo["family_catalog_history"])
        assert len(repo["shared_build_snapshots"]) == 5
        assert all(s[k] for s in repo["shared_build_snapshots"] for k in BUILD if k != "lean/formalization.yaml")
        for state in repo["family_snapshots"]:
            assert all(state[p] == original[p] for p in FAMILY if p not in (*LOGS, PAPER))
            paper = repo["tree_contents"][state[PAPER]]
            assert {p:v for p, v in paper.items() if p != "AGENT_NOTES.md"} == upstream["tree_contents"][original[PAPER]]
    assert all(mirror["family_snapshots"][-1][p] in mirror["payloads"] for p in LOGS)


def test_formal_source_coverage_and_key_quantifiers():
    formal = json.loads((ROOT/"results/ppt2_versions.json").read_text(encoding="utf8"))["formal"]
    assert formal["solution_count"] == 306
    assert formal["raw_solution_token_hits"] == []
    assert formal["unreachable_solution_modules"] == []
    c = formal["closures"]
    assert len(c["OAI.Analysis.Quantum.DimensionTen.Main"]) == 129
    assert len(c["OAI.Analysis.Quantum.DimensionTen.Channel"]) == 148
    extra = "OAI.InformationTheory.Entanglement."
    assert sum(x.startswith(extra) for x in c[extra+"Main"]) == 151
    for name in ("Channel","Pair"):
        assert formal["challenges"][name]["raw_sensitive_tokens"] == ["sorry"]
    sig = formal["key_declarations"]
    assert "hgap :" in sig[extra+"KeyRates/secure_key_rate_zero"]
    assert "hjoint :" in sig[extra+"ArbitraryPurificationConsumer/arbitrary_purification_tested_gap"]
    assert "hMs :" in sig[extra+"FullQuantumConsumer/full_quantum_factorized_gap"]
    assert "distillableSecretKey" in sig["OAI.InformationTheory.DimensionTen.StateKey/main_state"]
