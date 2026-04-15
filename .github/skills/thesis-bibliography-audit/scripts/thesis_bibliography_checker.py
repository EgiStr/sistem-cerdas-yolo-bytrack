#!/usr/bin/env python3
"""Deterministic bibliography integrity checker.

Checks:
- cited keys in manuscript files
- keys present in BibTeX
- missing-in-bib, unused-in-text, duplicate keys
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

CITE_RE = re.compile(
    r"\\(?:cite|parencite|textcite|autocite|citep|citet|footcite|supercite)\*?\{([^}]+)\}",
    flags=re.IGNORECASE,
)
# Pandoc-style citations should begin at a token boundary and contain at least
# one alphabetic character, so tokens like mAP@50 are not treated as citations.
PANDOC_CITE_RE = re.compile(r"(?<![A-Za-z0-9_])@((?=[A-Za-z0-9_:\-./]*[A-Za-z])[A-Za-z0-9_:\-./]+)")
BIB_KEY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thesis bibliography integrity checker")
    parser.add_argument("--bib", required=True, help="Path to .bib file")
    parser.add_argument("--manuscript", nargs="+", required=True, help="One or more .tex/.md files")
    parser.add_argument("--output", default="reports/thesis-bibliography-audit.md", help="Markdown report path")
    parser.add_argument(
        "--json-output",
        default="reports/thesis-bibliography-audit.json",
        help="JSON report path",
    )
    return parser.parse_args()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def strip_latex_comments(text: str) -> str:
    """Remove LaTeX comments while preserving escaped percent signs."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        cleaned_lines.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(cleaned_lines)


def extract_cited_keys(text: str) -> set[str]:
    text = strip_latex_comments(text)
    keys: set[str] = set()
    for match in CITE_RE.finditer(text):
        for key in (x.strip() for x in match.group(1).split(",")):
            if key:
                keys.add(key)
    for match in PANDOC_CITE_RE.finditer(text):
        key = match.group(1).strip()
        if key:
            keys.add(key)
    return keys


def get_bib_keys(text: str) -> list[str]:
    return [m.group(2) for m in BIB_KEY_RE.finditer(text)]


def render_md(
    bib_file: Path,
    manuscripts: list[Path],
    cited: set[str],
    bib_keys: set[str],
    duplicate_keys: dict[str, int],
) -> str:
    missing_in_bib = sorted(cited - bib_keys)
    unused_in_text = sorted(bib_keys - cited)

    lines: list[str] = []
    lines.append("# Thesis Bibliography Audit Report")
    lines.append("")
    lines.append(f"- Bib file: {bib_file}")
    lines.append("- Manuscript files:")
    for item in manuscripts:
        lines.append(f"  - {item}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Cited keys: {len(cited)}")
    lines.append(f"- Bib keys: {len(bib_keys)}")
    lines.append(f"- Missing in bib: {len(missing_in_bib)}")
    lines.append(f"- Unused in text: {len(unused_in_text)}")
    lines.append(f"- Duplicate keys: {len(duplicate_keys)}")
    lines.append("")
    lines.append("## Missing In Bib")
    lines.append("")
    lines.extend([f"- {k}" for k in missing_in_bib] or ["- None"])
    lines.append("")
    lines.append("## Unused In Text")
    lines.append("")
    lines.extend([f"- {k}" for k in unused_in_text] or ["- None"])
    lines.append("")
    lines.append("## Duplicate Keys")
    lines.append("")
    if duplicate_keys:
        lines.append("| Key | Count |")
        lines.append("|---|---:|")
        for key, count in sorted(duplicate_keys.items()):
            lines.append(f"| {key} | {count} |")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## Note")
    lines.append("")
    lines.append("This deterministic checker does not infer claim support. Use MCP evidence workflow for line-evidence validation.")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    bib_path = Path(args.bib)
    manuscript_paths = [Path(p) for p in args.manuscript]

    if not bib_path.exists():
        raise SystemExit(f"Bib file not found: {bib_path}")

    missing = [str(p) for p in manuscript_paths if not p.exists()]
    if missing:
        raise SystemExit(f"Manuscript file(s) not found: {', '.join(missing)}")

    cited: set[str] = set()
    for path in manuscript_paths:
        cited |= extract_cited_keys(read_text(path))

    bib_raw = read_text(bib_path)
    bib_keys_list = get_bib_keys(bib_raw)
    counter = Counter(bib_keys_list)
    duplicate_keys = {k: v for k, v in counter.items() if v > 1}
    bib_keys = set(bib_keys_list)

    output_path = Path(args.output)
    json_path = Path(args.json_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    md = render_md(bib_path, manuscript_paths, cited, bib_keys, duplicate_keys)
    output_path.write_text(md, encoding="utf-8")

    payload = {
        "bib": str(bib_path),
        "manuscripts": [str(p) for p in manuscript_paths],
        "summary": {
            "cited_keys": len(cited),
            "bib_keys": len(bib_keys),
            "missing_in_bib": len(cited - bib_keys),
            "unused_in_text": len(bib_keys - cited),
            "duplicate_keys": len(duplicate_keys),
        },
        "missing_in_bib": sorted(cited - bib_keys),
        "unused_in_text": sorted(bib_keys - cited),
        "duplicate_keys": duplicate_keys,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Wrote markdown report: {output_path}")
    print(f"Wrote JSON report: {json_path}")


if __name__ == "__main__":
    main()
