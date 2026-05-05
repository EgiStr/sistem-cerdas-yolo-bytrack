#!/usr/bin/env python3
"""Validate mandatory report contract for audit outputs."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REQUIRED_HEADINGS = [
    "## Ringkasan eksekutif",
    "## Temuan",
    "## Tabel audit integritas sitasi",
    "## Tabel evidence",
    "## Log alur",
    "## Claim table manual",
]

LINE_EVIDENCE_RE = re.compile(r"[A-Za-z0-9_./\\-]+\.md:[Ll]\d+")
STATUS_RE = re.compile(r"\b(supported|partially-supported|unsupported|unverifiable)\b", re.IGNORECASE)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: validate_report_contract.py <report.md>")
        return 2

    report_path = Path(sys.argv[1])
    if not report_path.exists():
        print(f"Report not found: {report_path}")
        return 2

    text = report_path.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()

    missing = [h for h in REQUIRED_HEADINGS if h.lower() not in lower]
    if missing:
        print("Missing required section(s):")
        for item in missing:
            print(f"- {item}")
        return 1

    if not STATUS_RE.search(text):
        print("No valid claim status labels found in report.")
        return 1

    if not LINE_EVIDENCE_RE.search(text):
        print("No line evidence token found (expected pattern like path/file.md:L12).")
        return 1

    print("Report contract validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
