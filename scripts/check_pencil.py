import json
from pathlib import Path
from src.ppt2_pencil import pencil_certificate

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cert = pencil_certificate(root / "inputs/family272/preprint/build/source/sections/certificate.tex")
    path = root / "results/ppt2_pencil.json"
    path.write_text(json.dumps(cert, indent=2)+"\n", encoding="utf-8")
    print(cert["specializations"], cert["quadratic_trace_gram_det_mod_41"])
