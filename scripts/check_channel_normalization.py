"""Recompute the same-dimension CPTP pair from the frozen paper matrices."""
import hashlib
import json
from pathlib import Path

from src.audit_ppt2_fam272 import paper_blocks
from src.channel_normalization import normalization_certificate


def main():
    root = Path(__file__).resolve().parents[1]
    paper = root / "inputs/family272/preprint/build/source/sections/certificate.tex"
    certificate = normalization_certificate(paper_blocks(paper.read_text(encoding="utf8")))
    certificate["certificate_tex_sha256"] = hashlib.sha256(paper.read_bytes()).hexdigest()
    output = root / "results/channel_normalization.json"
    output.write_text(json.dumps(certificate, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

