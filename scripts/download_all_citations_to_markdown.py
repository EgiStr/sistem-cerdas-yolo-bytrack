import json
import re
import ssl
import urllib.error
import urllib.request
from pathlib import Path

from markdownify import markdownify as md
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
TEX_FILES = [
    ROOT / "docs" / "DRAFT" / "1-pendahuluan.tex",
    ROOT / "docs" / "DRAFT" / "2-tinjauan-pustaka.tex",
    ROOT / "docs" / "DRAFT" / "3-metodologi-penelitian.tex",
    ROOT / "docs" / "DRAFT" / "4-hasil-pembahasan.tex",
]
BIB_PATH = ROOT / "docs" / "DRAFT" / "pustaka.bib"
PDF_DIR = ROOT / "evidence" / "pdfs"
HTML_DIR = ROOT / "evidence" / "html"
MD_DIR = ROOT / "evidence" / "mcp_markdown"
SUMMARY_JSON = ROOT / "evidence" / "all_citation_download_markdown_summary.json"
NON_MCP_FALLBACK_MD = ROOT / "evidence" / "fallback_non_mcp_research.md"


def parse_bib_entries(text: str):
    out, i, n = [], 0, len(text)
    while i < n:
        at = text.find("@", i)
        if at < 0:
            break
        brace = text.find("{", at)
        if brace < 0:
            break
        entry_type = text[at + 1 : brace].strip().lower()
        comma = text.find(",", brace + 1)
        if comma < 0:
            break
        key = text[brace + 1 : comma].strip()
        depth, j = 1, brace + 1
        while j < n and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        body = text[comma + 1 : j - 1]
        out.append({"type": entry_type, "key": key, "body": body})
        i = j
    return out


def split_top_level_fields(body: str):
    fields, buf = [], []
    depth, in_q, prev = 0, False, ""
    for ch in body:
        if ch == '"' and prev != "\\":
            in_q = not in_q
        if not in_q:
            if ch == "{":
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                token = "".join(buf).strip()
                if token:
                    fields.append(token)
                buf = []
                prev = ch
                continue
        buf.append(ch)
        prev = ch
    token = "".join(buf).strip()
    if token:
        fields.append(token)
    return fields


def clean_value(v: str) -> str:
    v = v.strip()
    if (v.startswith("{") and v.endswith("}")) or (v.startswith('"') and v.endswith('"')):
        v = v[1:-1].strip()
    return v


def parse_fields(body: str):
    data = {}
    for token in split_top_level_fields(body):
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        data[k.strip().lower()] = clean_value(v)
    return data


def parse_cited_keys(tex_path: Path):
    if not tex_path.exists():
        return []
    pattern = re.compile(r"\\(?:[A-Za-z]*cite[A-Za-z]*|cite)\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}")
    keys = []
    for line in tex_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        clean = re.sub(r"(?<!\\)%.*$", "", line)
        for m in pattern.finditer(clean):
            keys.extend([k.strip() for k in m.group(1).split(",") if k.strip()])
    return keys


def normalize_doi(doi: str):
    if not doi:
        return ""
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    return doi.strip().strip("/")


def extract_url(raw: str):
    if not raw:
        return ""
    m = re.search(r"\\url\{([^}]+)\}", raw)
    if m:
        return m.group(1).strip()
    raw = raw.strip()
    return raw if raw.startswith("http://") or raw.startswith("https://") else ""


def url_candidates(entry: dict):
    urls = []
    src_url = entry.get("url", "")
    doi = entry.get("doi", "")

    if src_url:
        urls.append(src_url)
        if "arxiv.org/abs/" in src_url:
            abs_id = src_url.split("/abs/")[-1]
            urls.append(f"https://arxiv.org/pdf/{abs_id}.pdf")

    if doi:
        urls.append(f"https://doi.org/{doi}")

    # Keep deterministic order and remove duplicates.
    out = []
    seen = set()
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def detect_kind(content_type: str, payload: bytes):
    header = (content_type or "").lower()
    if payload.startswith(b"%PDF") or "application/pdf" in header:
        return "pdf"
    if "text/html" in header or payload[:512].lower().find(b"<html") >= 0 or payload[:512].lower().find(b"<!doctype") >= 0:
        return "html"
    return "unknown"


def fetch_url(url: str):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "text/html,application/pdf,*/*;q=0.8",
        },
    )
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(req, timeout=30, context=ssl_ctx) as resp:
        payload = resp.read()
        content_type = resp.headers.get("Content-Type", "")
        final_url = resp.geturl()
    kind = detect_kind(content_type, payload)
    return kind, payload, final_url, content_type


def convert_pdf_to_markdown(pdf_path: Path):
    reader = PdfReader(str(pdf_path))
    lines = [f"# Source: {pdf_path.name}", ""]
    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        text = re.sub(r"\r\n?", "\n", text)
        lines.append(f"## Page {i}")
        lines.append("")
        lines.append(text.strip() if text.strip() else "(empty)")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def convert_html_to_markdown(html_text: str, source_name: str):
    body_md = md(html_text, heading_style="ATX")
    return f"# Source: {source_name}\n\n{body_md.strip()}\n"


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    MD_DIR.mkdir(parents=True, exist_ok=True)

    bib_entries = {}
    bib_text = BIB_PATH.read_text(encoding="utf-8", errors="ignore")
    for entry in parse_bib_entries(bib_text):
        fields = parse_fields(entry["body"])
        bib_entries[entry["key"]] = {
            "type": entry["type"],
            "title": fields.get("title", ""),
            "doi": normalize_doi(fields.get("doi", "")),
            "url": extract_url(fields.get("url", "") or fields.get("howpublished", "")),
        }

    cited_keys = []
    for tex in TEX_FILES:
        cited_keys.extend(parse_cited_keys(tex))
    unique_cited = sorted(set(cited_keys))

    rows = []
    for key in unique_cited:
        md_path = MD_DIR / f"{key}.md"
        existing_pdf = PDF_DIR / f"{key}.pdf"
        existing_html = HTML_DIR / f"{key}.html"
        row = {
            "key": key,
            "status": "failed",
            "source_kind": "",
            "source_url": "",
            "source_file": "",
            "markdown_file": str(md_path.relative_to(ROOT)).replace("\\", "/"),
            "note": "",
            "mcp_research_used": False,
            "fallback_class": "",
        }

        entry = bib_entries.get(key)
        if not entry:
            row["note"] = "key tidak ditemukan di pustaka.bib"
            row["fallback_class"] = "non-mcp-metadata"
            if not md_path.exists():
                md_path.write_text(
                    f"# Source: metadata-only\n\n- key: {key}\n- status: key tidak ditemukan di pustaka.bib\n",
                    encoding="utf-8",
                )
            rows.append(row)
            continue

        # Reuse previously downloaded sources when available.
        if existing_pdf.exists():
            try:
                md_text = convert_pdf_to_markdown(existing_pdf)
                md_path.write_text(md_text, encoding="utf-8")
                row.update(
                    {
                        "status": "ok",
                        "source_kind": "pdf",
                        "source_url": "local-existing",
                        "source_file": str(existing_pdf.relative_to(ROOT)).replace("\\", "/"),
                        "note": "reused existing pdf",
                    }
                )
                rows.append(row)
                continue
            except Exception:
                pass

        if existing_html.exists():
            try:
                html_text = existing_html.read_text(encoding="utf-8", errors="ignore")
                md_text = convert_html_to_markdown(html_text, existing_html.name)
                md_path.write_text(md_text, encoding="utf-8")
                row.update(
                    {
                        "status": "ok",
                        "source_kind": "html",
                        "source_url": "local-existing",
                        "source_file": str(existing_html.relative_to(ROOT)).replace("\\", "/"),
                        "note": "reused existing html",
                    }
                )
                rows.append(row)
                continue
            except Exception:
                pass

        candidates = url_candidates(entry)
        if not candidates:
            row["note"] = "tidak ada URL/DOI untuk diunduh"
            row["fallback_class"] = "non-mcp-metadata"
            if not md_path.exists():
                md_path.write_text(
                    (
                        f"# Source: metadata-only\n\n"
                        f"- key: {key}\n"
                        f"- title: {entry.get('title', '')}\n"
                        f"- doi: {entry.get('doi', '')}\n"
                        f"- url: {entry.get('url', '')}\n"
                        f"- status: tidak ada URL/DOI untuk diunduh\n"
                    ),
                    encoding="utf-8",
                )
            rows.append(row)
            continue

        for candidate in candidates:
            try:
                kind, payload, final_url, content_type = fetch_url(candidate)
            except urllib.error.HTTPError as e:
                row["note"] = f"HTTPError {e.code} pada {candidate}"
                continue
            except Exception as e:
                row["note"] = f"gagal akses {candidate}: {str(e)[:180]}"
                continue

            if kind == "pdf":
                pdf_path = PDF_DIR / f"{key}.pdf"
                pdf_path.write_bytes(payload)
                try:
                    md_text = convert_pdf_to_markdown(pdf_path)
                except Exception as e:
                    row["note"] = f"PDF terunduh tapi gagal parse: {str(e)[:180]}"
                    continue

                md_path = MD_DIR / f"{key}.md"
                md_path.write_text(md_text, encoding="utf-8")
                row.update(
                    {
                        "status": "ok",
                        "source_kind": "pdf",
                        "source_url": final_url,
                        "source_file": str(pdf_path.relative_to(ROOT)).replace("\\", "/"),
                        "note": f"content-type: {content_type}",
                    }
                )
                break

            if kind == "html":
                html_path = HTML_DIR / f"{key}.html"
                html_text = payload.decode("utf-8", errors="ignore")
                html_path.write_text(html_text, encoding="utf-8")
                md_text = convert_html_to_markdown(html_text, html_path.name)

                md_path = MD_DIR / f"{key}.md"
                md_path.write_text(md_text, encoding="utf-8")
                row.update(
                    {
                        "status": "ok",
                        "source_kind": "html",
                        "source_url": final_url,
                        "source_file": str(html_path.relative_to(ROOT)).replace("\\", "/"),
                        "note": f"content-type: {content_type}",
                    }
                )
                break

            row["note"] = f"konten tidak dikenali dari {candidate} (ctype={content_type})"

        if row["status"] != "ok":
            # Final fallback: write markdown from metadata so every citation has an md artifact.
            md_path.write_text(
                (
                    f"# Source: metadata-fallback\n\n"
                    f"- key: {key}\n"
                    f"- title: {entry.get('title', '')}\n"
                    f"- doi: {entry.get('doi', '')}\n"
                    f"- url: {entry.get('url', '')}\n"
                    f"- note: {row.get('note', '')}\n"
                ),
                encoding="utf-8",
            )
            row["source_kind"] = "metadata"
            row["source_file"] = "metadata-only"
            row["fallback_class"] = "non-mcp-metadata"
            row["note"] = f"{row.get('note', '')} | fallback metadata markdown dibuat".strip()

        rows.append(row)

    summary = {
        "total_unique_cited_keys": len(unique_cited),
        "ok_count": sum(1 for r in rows if r["status"] == "ok"),
        "failed_count": sum(1 for r in rows if r["status"] != "ok"),
        "pdf_count": sum(1 for r in rows if r["source_kind"] == "pdf"),
        "html_count": sum(1 for r in rows if r["source_kind"] == "html"),
        "non_mcp_fallback_count": sum(1 for r in rows if r.get("fallback_class") == "non-mcp-metadata"),
        "non_mcp_fallback_keys": [r["key"] for r in rows if r.get("fallback_class") == "non-mcp-metadata"],
        "rows": rows,
    }

    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fallback_rows = [r for r in rows if r.get("fallback_class") == "non-mcp-metadata"]
    md_lines = [
        "# Fallback Non-MCP Research",
        "",
        "Daftar sitasi yang tidak berhasil diambil full-text via HTTP langsung dan akhirnya memakai metadata fallback.",
        "",
        f"- Total: {len(fallback_rows)}",
        "",
        "| No | Key | Alasan Fallback | File Markdown |",
        "|----|-----|-----------------|---------------|",
    ]
    for i, r in enumerate(fallback_rows, 1):
        md_lines.append(
            f"| {i} | {r['key']} | {r.get('note', '').replace('|','/')} | {r.get('markdown_file','')} |"
        )
    md_lines.append("")
    md_lines.append("Catatan: item di atas perlu review manual/akses institusional bila ingin validasi full-text.")
    NON_MCP_FALLBACK_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ["total_unique_cited_keys", "ok_count", "failed_count", "pdf_count", "html_count"]}, ensure_ascii=False, indent=2))
    print(str(SUMMARY_JSON))


if __name__ == "__main__":
    main()
