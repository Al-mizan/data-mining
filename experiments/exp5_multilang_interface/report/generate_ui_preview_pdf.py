#!/usr/bin/env python3
"""Render a concise 1-page landscape PDF of the Exp5 UI Preview for lab report submission."""

import subprocess
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
TARGETS = [
    ("ui_preview_short.html", "Exp5_UI_Preview_Short.pdf"),
    ("ui_preview_mobile.html", "Exp5_UI_Preview_Mobile.pdf"),
]


def main() -> None:
    for html_name, pdf_name in TARGETS:
        html_path = REPORT_DIR / html_name
        pdf_path = REPORT_DIR / pdf_name
        if not html_path.exists():
            continue
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            str(html_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Chrome failed ({res.returncode}): {res.stderr}")
        print(f"Generated PDF: {pdf_path}")


if __name__ == "__main__":
    main()
