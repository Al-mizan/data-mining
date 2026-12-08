#!/usr/bin/env python3
"""Render Exp3_J48_Decision_Tree_Report.html and .pdf from template.html and tree PNGs."""

import base64
import subprocess
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
TREES_DIR = REPORT_DIR.parent / "trees"

with open(TREES_DIR / "tree_initial_modified.png", "rb") as f:
    b64_init = base64.b64encode(f.read()).decode("utf-8")

with open(TREES_DIR / "tree_refined_modified.png", "rb") as f:
    b64_ref = base64.b64encode(f.read()).decode("utf-8")

template_path = REPORT_DIR / "template.html"
html_out_path = REPORT_DIR / "Exp3_J48_Decision_Tree_Report.html"
pdf_out_path = REPORT_DIR / "Exp3_J48_Decision_Tree_Report.pdf"

html_content = (
    template_path.read_text(encoding="utf-8")
    .replace("__B64_INIT__", b64_init)
    .replace("__B64_REF__", b64_ref)
)
html_out_path.write_text(html_content, encoding="utf-8")
print(f"HTML report generated: {html_out_path}")

cmd = [
    "google-chrome",
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_out_path}",
    str(html_out_path),
]
res = subprocess.run(cmd, capture_output=True, text=True)
print("Chrome return code:", res.returncode)
if res.stderr:
    print("Chrome stderr:", res.stderr)
if res.returncode == 0:
    print(f"PDF file generated successfully: {pdf_out_path}")
