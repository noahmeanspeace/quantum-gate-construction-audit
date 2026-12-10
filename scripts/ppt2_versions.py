"""Inventory the complete default-branch histories of the two public family 272 trees.

Run with --sync once to clone the pinned histories and recover old attachment bytes.
The default verifies local evidence using Git with lazy fetching disabled.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pymupdf

from .sync_ppt2_family272 import BASE, PAPER, REV, UP, blob, fetch, put, verify


ROOT = BASE.parents[1]
VERSIONS = BASE.with_name("family272_versions")
ENTANGLEMENT = "lean/OAI/InformationTheory/Entanglement"
FORMAL_DIRS = tuple("lean/OAI/" + path for path in (
    "Analysis/Quantum/DimensionTen", "Analysis/Quantum/PPTSquare",
    "InformationTheory/DimensionTen", "InformationTheory/SecretKey")) + (ENTANGLEMENT,)
TARGET_FILES = tuple("lean/ComparatorChallenges/DimensionTen" + name + suffix
                     for name in ("Pair", "Channel") for suffix in (".json", ".lean"))
LOGS = tuple("checks/comparator-2026-10-26/logs/DimensionTen" + name + ".log"
             for name in ("Pair", "Channel"))
FAMILY = (PAPER, *FORMAL_DIRS, *TARGET_FILES, "lean/docs/272.md", *LOGS)
BUILD = ("lean/lean-toolchain", "lean/lake-manifest.json", "lean/lakefile.lean",
         "lean/formalization.yaml")


def git(repo, *args, stdin=None, online=False):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    if not online:
        env["GIT_NO_LAZY_FETCH"] = "1"
    return subprocess.run(["git", "--git-dir=" + str(repo), *args], cwd=ROOT, input=stdin,
                          check=True, stdout=subprocess.PIPE, env=env).stdout


def local_payload(path):
    if path.startswith(ENTANGLEMENT+"/"):
        return VERSIONS/path
    if path in LOGS:
        return ROOT / "inputs/historical_comparator" / Path(path).name
    if path.startswith(PAPER + "/"):
        suffix = path[len(PAPER)+1:]
        return BASE / ("community/AGENT_NOTES.md" if suffix == "AGENT_NOTES.md"
                       else "preprint/" + suffix)
    return BASE / path


def tree_files(repo, tree, recursive=True):
    result = {}
    args = ["-r"] if recursive else []
    for line in git(repo, "ls-tree", *args, tree).decode().splitlines():
        head, path = line.split("\t", 1)
        mode, kind, oid = head.split()
        if not recursive and kind == "tree":
            continue
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError(f"Unsupported attachment {path} ({mode})")
        result[path] = oid
    return result


def audit_history(name, pin, nickname, sync):
    repo = VERSIONS / (nickname+".git")
    if sync and not repo.exists():
        subprocess.run(["git", "clone", "--quiet", "--bare", "--single-branch", "--no-tags",
                        "--filter=blob:none", f"https://github.com/{name}.git", str(repo)], check=True)
    if git(repo, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError(f"Shallow history for {name}")
    commits = [row.split("\t") for row in git(repo, "log", "--reverse", "--topo-order",
               "--format=%H%x09%cI", pin).decode().splitlines()]
    paths = (*FAMILY, *BUILD)
    directories = (PAPER, *FORMAL_DIRS)
    parents = dict.fromkeys(path if path in directories else path.rsplit("/", 1)[0] for path in paths)
    # A promisor clone can resolve a blob's path while lacking its bytes.
    # Query tree objects only, then read the authoritative entries of each parent.
    requests = [f"{commit}:{path}" for commit, _ in commits for path in parents]
    output = git(repo, "cat-file", "--batch-check=%(objectname)", "--buffer",
                 stdin=("\n".join(requests)+"\n").encode()).decode().splitlines()
    if len(output) != len(requests):
        raise ValueError("Incomplete Git object inventory")
    snapshots, builds, revisions, parent_files = [], [], [], {}
    for i, (commit, date) in enumerate(commits):
        offset = i*len(parents)
        raw = output[offset:offset+len(parents)]
        dirs = {p: None if s == r+" missing" else s
                for p, r, s in zip(parents, requests[offset:], raw)}
        ids = []
        for path in paths:
            if path in directories:
                ids.append(dirs[path])
                continue
            parent, file = path.rsplit("/", 1)
            tree = dirs[parent]
            if tree and tree not in parent_files:
                parent_files[tree] = tree_files(repo, tree, recursive=False)
            ids.append(parent_files[tree].get(file) if tree else None)
        if any(v is not None and not re.fullmatch(r"[0-9a-f]{40}", v) for v in ids):
            raise ValueError("Unexpected object response")
        subset = dict(zip(FAMILY, ids[:len(FAMILY)]))
        build = dict(zip(BUILD, ids[len(FAMILY):]))
        if subset not in snapshots:
            snapshots.append(subset)
        if build not in builds:
            builds.append(build)
        revisions.append({"commit": commit, "committed": date, "family": snapshots.index(subset),
                          "shared_build": builds.index(build)})
    payloads, inventory = {}, {}
    if sync:
        def recover_current(item):
            path, oid = item
            remote = ENTANGLEMENT+"/"+path
            file = local_payload(remote)
            if not file.exists():
                data = fetch(f"https://raw.githubusercontent.com/{name}/{pin}/{remote}")
                if blob(data) != oid:
                    raise ValueError("Supplementary source hash mismatch: "+remote)
                put(file, data)
        with ThreadPoolExecutor(max_workers=10) as workers:
            list(workers.map(recover_current, tree_files(repo, pin+":"+ENTANGLEMENT).items()))
    for state in snapshots:
        for path, oid in state.items():
            if oid is None:
                continue
            if path in (PAPER, *FORMAL_DIRS):
                if oid not in inventory:
                    inventory[oid] = tree_files(repo, oid)
                files = {path+"/"+s: h for s, h in inventory[oid].items()}
            else:
                files = {path: oid}
            for remote, h in files.items():
                if h in payloads:
                    continue
                file = local_payload(remote)
                data = file.read_bytes() if file.is_file() else b""
                if blob(data) != h:
                    file = VERSIONS/"blobs"/h
                    if sync and not file.exists():
                        put(file, git(repo, "cat-file", "blob", h, online=True))
                    data = file.read_bytes()
                if blob(data) != h:
                    raise ValueError(f"Attachment hash mismatch for {remote}")
                payloads[h] = {"local": file.relative_to(ROOT).as_posix(),
                               "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    build_payloads = {}
    for state in builds:
        for remote, oid in state.items():
            if not oid or oid in build_payloads:
                continue
            path = BASE/remote
            data = path.read_bytes()
            if blob(data) != oid:
                path = VERSIONS/"blobs"/oid
                if sync and not path.exists():
                    commit = next(r["commit"] for r in revisions if builds[r["shared_build"]][remote] == oid)
                    data = fetch(f"https://raw.githubusercontent.com/{name}/{commit}/{remote}")
                    if blob(data) != oid:
                        raise ValueError(remote+" historical build hash mismatch")
                    put(path, data)
                data = path.read_bytes()
            if blob(data) != oid:
                raise ValueError(remote+" build hash mismatch")
            build_payloads[oid] = {"local": path.relative_to(ROOT).as_posix(),
                                   "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    current = snapshots[revisions[-1]["family"]]
    for path in (*TARGET_FILES, "lean/docs/272.md"):
        if current[path] != blob(local_payload(path).read_bytes()):
            raise ValueError("Missing published target or scope: "+path)
    catalogs = []
    for commit in git(repo, "log", "--reverse", "--format=%H", pin, "--", "overview.tex").decode().splitlines():
        oid = git(repo, "ls-tree", commit, "--", "overview.tex").decode().split()[2]
        file = BASE/"overview.tex"
        if blob(file.read_bytes()) != oid:
            file = VERSIONS/"blobs"/oid
            if sync and not file.exists():
                data = fetch(f"https://raw.githubusercontent.com/{name}/{commit}/overview.tex")
                if blob(data) != oid:
                    raise ValueError("Historical catalog hash mismatch")
                put(file, data)
        data = file.read_bytes()
        if blob(data) != oid:
            raise ValueError("Historical catalog hash mismatch")
        rows = [line for line in data.decode().splitlines() if line.startswith(r"\resultentry{272}")]
        if len(rows) != 1:
            raise ValueError("Expected a unique family 272 catalog entry")
        catalogs.append({"commit": commit, "git_blob": oid, "sha256": hashlib.sha256(data).hexdigest(),
                         "local": file.relative_to(ROOT).as_posix(),
                         "entry_sha256": hashlib.sha256(rows[0].encode()).hexdigest(),
                         "paper_paths": re.findall(r"preprints/[^}]+\.pdf", rows[0])})
    return {"url": f"https://github.com/{name}", "pin": pin, "revisions": revisions,
            "family_snapshots": snapshots, "shared_build_snapshots": builds,
            "tree_contents": inventory, "payloads": payloads, "shared_build_payloads": build_payloads,
            "family_catalog_history": catalogs}


def formal_inventory():
    root = BASE/"lean"
    sources = {p.relative_to(base).with_suffix("").as_posix().replace("/", "."):
               p.read_text(encoding="utf8") for base in (root, VERSIONS/"lean")
               for p in (base/"OAI").rglob("*.lean")}
    pattern = r"(?m)^\s*(?:(?:public|private|meta)\s+)*import\s+(OAI[.\w]+)"
    graph = {m: re.findall(pattern, body) for m, body in sources.items()}
    def closure(target):
        seen, todo = set(), [target]
        while todo:
            mod = todo.pop()
            if mod not in seen:
                seen.add(mod)
                todo.extend(graph[mod])
        return sorted(seen)
    target_modules = ["OAI.Analysis.Quantum.DimensionTen.Main", "OAI.Analysis.Quantum.DimensionTen.Channel",
                      "OAI.InformationTheory.DimensionTen.StateKey", "OAI.InformationTheory.SecretKey.DimensionTen",
                      "OAI.InformationTheory.Entanglement.Main"]
    closures = {name: closure(name) for name in target_modules}
    forbidden = re.compile(r"\b(sorry|admit|sorryAx|axiom|axioms|native_decide|ofReduceBool|ofReduceNat|"
                           r"implemented_by|extern|unsafe)\b")
    # Scan raw bytes including comments. An empty result is conservative.
    hits = [{"module": m, "line": i, "token": match[0]} for m, body in sorted(sources.items())
            for i, line in enumerate(body.splitlines(), 1) for match in forbidden.finditer(line)]
    challenges = {}
    for name in ("Pair", "Channel"):
        path = root/"ComparatorChallenges"/("DimensionTen"+name)
        body = path.with_suffix(".lean").read_text(encoding="utf8")
        challenges[name] = {"descriptor": json.loads(path.with_suffix(".json").read_text()),
                            "raw_sensitive_tokens": forbidden.findall(body)}
    # Capture actual declarations including premises at the paper/formal boundary.
    key_signatures = {}
    for suffix, names in {
        "DimensionTen.StateKey": ["main_state"],
        "SecretKey.DimensionTen": ["main_state_conditional", "pptInput", "transferInput", "main_state"],
        "Entanglement.MainStateAlgebra": ["main_state_algebra"],
        "Entanglement.FullQuantumConsumer": ["full_quantum_factorized_gap"],
        "Entanglement.ArbitraryPurificationConsumer": ["arbitrary_purification_tested_gap"],
        "Entanglement.PhysicalHistoryRealization": ["physical_history_realization"],
        "Entanglement.KeyRates": ["secure_key_rate_zero"],
        "Entanglement.CombinatorialMain": ["combinatorial_algebraic_clauses"],
    }.items():
        mod = "OAI.InformationTheory."+suffix
        for name in names:
            match = re.search(r"(?ms)^theorem "+name+r"\b.*?(?=\s+:=\s*(?:by\b|\n|⟨))", sources[mod])
            if not match:
                raise ValueError(f"Missing declaration {mod}.{name}")
            key_signatures[mod+"/"+name] = match[0]
    return {"closures": closures, "solution_count": len(sources), "raw_solution_token_hits": hits,
            "key_declarations": key_signatures,
            "unreachable_solution_modules": sorted(set(sources)-set().union(*closures.values())),
            "challenges": challenges}


def version_audit(sync=False):
    frozen = verify()
    repos = {name: audit_history(name, pin, nickname, sync)
             for (name, pin), nickname in ((UP, "upstream"), (REV, "community"))}
    observed = VERSIONS/"retrieval.json"
    if sync and not observed.exists():
        heads = {name: subprocess.check_output(
            ["git", "ls-remote", f"https://github.com/{name}.git", "HEAD"],
            cwd=ROOT, text=True).split()[0] for name, _ in (UP, REV)}
        put(observed, (json.dumps({"checked_utc": datetime.now(timezone.utc).isoformat(), "public_heads": heads},
                                  indent=2)+"\n").encode())
    with pymupdf.open(BASE/"preprint/paper.pdf") as pdf:
        paper = {"pages": len(pdf), "embedded_files": pdf.embfile_names(),
                 "theorems_on_page_2": [tag for tag in ("Theorem 1.1", "Theorem 1.2", "Theorem 1.3")
                                         if tag in pdf[1].get_text()]}
    return {"original_freeze_utc": frozen["retrieved_utc"], "history_observation": json.loads(observed.read_bytes()),
            "paper_pdf": paper, "repositories": repos,
            "formal": formal_inventory()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", action="store_true")
    audit = version_audit(parser.parse_args().sync)
    target = ROOT/"results/ppt2_versions.json"
    target.write_text(json.dumps(audit, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(target)
