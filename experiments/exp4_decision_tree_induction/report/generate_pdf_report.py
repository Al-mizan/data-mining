#!/usr/bin/env python3
"""Render Exp4_Decision_Tree_Induction_Report.html and .pdf from template.html."""

import base64
import subprocess
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
TREES_DIR = REPORT_DIR.parent / "trees"

with open(TREES_DIR / "python_c45_tree.png", "rb") as f:
    b64_tree = base64.b64encode(f.read()).decode("utf-8")

template_path = REPORT_DIR / "template.html"
html_out_path = REPORT_DIR / "Exp4_Decision_Tree_Induction_Report.html"
pdf_out_path = REPORT_DIR / "Exp4_Decision_Tree_Induction_Report.pdf"

html_content = template_path.read_text(encoding="utf-8").replace("__B64_TREE__", b64_tree)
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
if res.returncode == 0:
    print(f"PDF generated: {pdf_out_path}")
