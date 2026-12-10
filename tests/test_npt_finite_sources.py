from pathlib import Path
import re
import sys

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sync_npt_v1 import verify


def test_frozen_sources_and_history():
    inputs = ROOT / "inputs"
    assert verify(inputs) == 9
    history = (inputs / "npt_history.html").read_text(encoding="utf-8")
    assert re.findall(r"<strong>\[(v\d+)\]</strong>", history) == ["v1"]
    assert "Wed, 25 Nov 2026 18:58:48 UTC" in history
    assert not re.search(r'href="[^"]+/anc(?:/|")', history)
    anc = (inputs / "npt_v1_anc_response.html").read_text(encoding="utf-8")
    assert "There are no ancillary files for" in anc and "2611.34921v1" in anc


def test_pdf_and_tex_publish_same_coefficients():
    inputs = ROOT / "inputs"
    with pymupdf.open(inputs / "npt_v1.pdf") as pdf:
        assert len(pdf) == 9
        page = pdf[6].get_text().replace("−", "-")
    pdf_list = page.split("order, the coefficients", 1)[1].split("These coefficients", 1)[0]
    tex = (inputs / "npt_v1_paper.tex").read_text(encoding="utf-8")
    tex_list = tex.split(r"In this order, the coefficients $m_\pi$ are", 1)[1]
    tex_list = tex_list.split(r"\end{aligned}", 1)[0]
    pdf_numbers = list(map(int, re.findall(r"-?\d+", pdf_list)))
    tex_numbers = list(map(int, re.findall(r"-?\d+", tex_list)))
    assert len(pdf_numbers) == 24
    assert pdf_numbers == tex_numbers
