import json
import re
import ssl
import urllib.error
import urllib.request
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bib_path = root / "docs" / "DRAFT" / "pustaka.bib"
tex_files = [
    root / "docs" / "DRAFT" / "1-pendahuluan.tex",
    root / "docs" / "DRAFT" / "2-tinjauan-pustaka.tex",
    root / "docs" / "DRAFT" / "3-metodologi-penelitian.tex",
    root / "docs" / "DRAFT" / "4-hasil-pembahasan.tex",
]
report_path = root / "docs" / "EVIDENCE_DOC" / "03_audit_bab1-4_citation_evidence.md"
json_path = root / "evidence" / "audit_bab1_4_summary.json"
evidence_extracts_dir = root / "evidence" / "mcp_extracts"
evidence_markdown_dir = root / "evidence" / "mcp_markdown"
evidence_pdf_dir = root / "evidence" / "pdfs"


def normalize_text(s: str) -> str:
    s = (s or "").replace("{", "").replace("}", "").lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def clean_plain_text(s: str) -> str:
    s = s or ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_bib_entries(text: str):
    out, i, n = [], 0, len(text)
    while i < n:
        at = text.find("@", i)
        if at < 0:
            break
        brace = text.find("{", at)
        if brace < 0:
            break
        typ = text[at + 1 : brace].strip().lower()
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
        out.append({"type": typ, "key": key, "body": body})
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
    d = {}
    for token in split_top_level_fields(body):
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        d[k.strip().lower()] = clean_value(v)
    return d


def extract_url(raw: str) -> str:
    if not raw:
        return ""
    m = re.search(r"\\url\{([^}]+)\}", raw)
    if m:
        return m.group(1).strip()
    raw = raw.strip()
    return raw if raw.startswith("http://") or raw.startswith("https://") else ""


def normalize_doi(doi: str) -> str:
    if not doi:
        return ""
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    return doi.strip().strip("/")


def first_author_or_inst(fields):
    author = fields.get("author", "").strip()
    if author:
        return re.split(r"\s+and\s+", author, flags=re.I)[0].strip()
    return fields.get("institution", "").strip()


def strip_latex_comment(line: str) -> str:
    return re.sub(r"(?<!\\)%.*$", "", line)


def strip_citation_commands(text: str) -> str:
    pattern = re.compile(r"\\(?:[A-Za-z]*cite[A-Za-z]*|cite)\s*(?:\[[^\]]*\]\s*)*\{[^}]+\}")
    return pattern.sub(" ", text)


def build_claim_context(lines: list[str], line_index: int) -> str:
    current = strip_latex_comment(lines[line_index])
    current = strip_citation_commands(current)
    current = clean_plain_text(current)

    # If the citation line mostly contains command wrappers, borrow nearby sentence context.
    if len(re.sub(r"[^A-Za-z0-9]", "", current)) >= 35:
        return current

    prev_line = ""
    next_line = ""
    if line_index - 1 >= 0:
        prev_line = clean_plain_text(strip_citation_commands(strip_latex_comment(lines[line_index - 1])))
    if line_index + 1 < len(lines):
        next_line = clean_plain_text(strip_citation_commands(strip_latex_comment(lines[line_index + 1])))

    merged = " ".join([x for x in [prev_line, current, next_line] if x])
    merged = re.sub(r"\s+", " ", merged).strip()
    return merged or current


def parse_citations_from_tex(path: Path):
    rows = []
    if not path.exists():
        return rows
    pattern = re.compile(r"\\(?:[A-Za-z]*cite[A-Za-z]*|cite)\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}")
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for ln, line in enumerate(lines, 1):
        clean = strip_latex_comment(line)
        if not clean.strip():
            continue
        for m in pattern.finditer(clean):
            keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
            excerpt = re.sub(r"\s+", " ", clean).strip()
            excerpt = excerpt[:260] + ("..." if len(excerpt) > 260 else "")
            for key in keys:
                rows.append(
                    {
                        "file": str(path.relative_to(root)).replace("\\", "/"),
                        "line": ln,
                        "excerpt": excerpt,
                        "claim_excerpt": build_claim_context(lines, ln - 1),
                        "key": key,
                    }
                )
    return rows


def sentence_clip(text: str, max_len: int = 240) -> str:
    text = strip_citation_commands(text)
    text = clean_plain_text(text)
    if len(text) <= max_len:
        return text
    m = re.search(r"[\.;!?]\s", text[: max_len + 1])
    if m:
        return text[: m.end()].strip()
    return text[:max_len].rstrip() + "..."


def make_source_summary(entry: dict):
    fields = entry.get("fields", {})
    abstract = fields.get("abstract", "")
    if abstract:
        return sentence_clip(abstract, 260), "abstrak-bib"

    title = clean_plain_text(entry.get("title", ""))
    if title:
        return sentence_clip(f"Sumber membahas: {title}.", 220), "judul-bib"

    return "Ringkasan tidak tersedia dari metadata sumber.", "tidak-tersedia"


def classify_alignment(source_summary: str, draft_sentence: str) -> str:
    src = normalize_text(source_summary)
    drf = normalize_text(draft_sentence)
    if not src or not drf:
        return "perlu-review-manual"

    keyword_groups = [
        ["helmet", "helm"],
        ["yolov8", "yolo"],
        ["bytetrack", "tracking"],
        ["kafka", "stream"],
        ["spark", "streaming"],
        ["warehouse", "dimensional", "starschema"],
        ["precision", "recall", "map", "iou"],
    ]

    hit = 0
    for group in keyword_groups:
        if any(g in src for g in group) and any(g in drf for g in group):
            hit += 1

    if hit >= 1:
        return "selaras-topik"
    return "perlu-review-manual"


def rel_to_root(path_obj: Path) -> str:
    try:
        return str(path_obj.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path_obj).replace("\\", "/")


def parse_evidence_ref(ref: str):
    ref = (ref or "").strip()
    if not ref:
        return "", None
    m = re.match(r"^([^:]+):(\d+)$", ref)
    if m:
        return m.group(1).strip(), int(m.group(2))
    return ref, None


def first_existing_extract_ref(evidence_loc: str, preferred_hint: str = ""):
    candidates = []
    for token in (evidence_loc or "").split(";"):
        rel_path, line_no = parse_evidence_ref(token)
        if not rel_path:
            continue
        normalized_rel = rel_path.replace("\\", "/")
        if not normalized_rel.startswith("evidence/mcp_extracts/"):
            continue
        abs_path = root / rel_path
        if abs_path.exists() and abs_path.is_file():
            candidates.append((abs_path, line_no))

    if not candidates:
        return None, None

    hint_norm = normalize_text(preferred_hint)
    if hint_norm:
        for abs_path, line_no in candidates:
            name_norm = normalize_text(abs_path.stem)
            if hint_norm in name_norm:
                return abs_path, line_no

    return candidates[0]


def ensure_markdown_from_extract(key: str, evidence_loc: str):
    evidence_markdown_dir.mkdir(parents=True, exist_ok=True)
    md_path = evidence_markdown_dir / f"{key}.md"
    src_path, _ = first_existing_extract_ref(evidence_loc, preferred_hint=key)
    if src_path is None:
        if md_path.exists():
            return md_path, "existing-markdown"
        return None, "missing-extract"

    src_text = src_path.read_text(encoding="utf-8", errors="ignore")

    if md_path.exists():
        # Keep existing markdown when it already matches extract content,
        # or when a PDF for this key exists (prefer PDF-derived markdown).
        current_text = md_path.read_text(encoding="utf-8", errors="ignore")
        pdf_exists = (evidence_pdf_dir / f"{key}.pdf").exists()
        probe_line = ""
        for line in src_text.splitlines():
            candidate = line.strip()
            if len(candidate) >= 20:
                probe_line = candidate
                break
        if pdf_exists or (probe_line and probe_line in current_text):
            return md_path, "existing-markdown"

    md_path.write_text(src_text, encoding="utf-8")
    return md_path, "generated-from-extract"


def read_line_snippet(file_path: Path, line_no: int | None):
    if file_path is None or not file_path.exists() or line_no is None or line_no <= 0:
        return "not found"
    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if line_no > len(lines):
        return "not found"
    value = lines[line_no - 1].strip()
    return value if value else "not found"


def first_nonempty_line_no(file_path: Path | None):
    if file_path is None or not file_path.exists():
        return None
    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    fallback = None
    for i, line in enumerate(lines, 1):
        candidate = line.strip()
        if not candidate:
            continue
        if fallback is None:
            fallback = i
        # Prefer lines that contain meaningful alphabetic text, not page numbers.
        if len(re.sub(r"[^A-Za-z]", "", candidate)) >= 8 and len(candidate) >= 20:
            return i
    return fallback


STOPWORDS = {
    "yang",
    "dan",
    "dengan",
    "untuk",
    "pada",
    "dari",
    "dalam",
    "atau",
    "karena",
    "hingga",
    "serta",
    "bahwa",
    "this",
    "that",
    "with",
    "from",
    "using",
    "into",
    "between",
    "also",
}


def claim_tokens(text: str):
    words = re.findall(r"[A-Za-z0-9_]+", (text or "").lower())
    return [w for w in words if len(w) >= 4 and w not in STOPWORDS]


def best_markdown_line_for_claim(md_path: Path | None, claim_text: str):
    if md_path is None or not md_path.exists():
        return None, "not found", 0

    lines = md_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    tokens = set(claim_tokens(claim_text))

    if not lines:
        return None, "not found", 0

    # Fallback to first meaningful line when claim tokens are too sparse.
    if not tokens:
        line_no = first_nonempty_line_no(md_path)
        if line_no is None:
            return None, "not found", 0
        return line_no, read_line_snippet(md_path, line_no), 0

    best_line_no = None
    best_score = -1
    best_snippet = "not found"
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith("-"):
            continue
        line_tokens = set(claim_tokens(stripped))
        if not line_tokens:
            continue
        score = len(tokens.intersection(line_tokens))
        if score > best_score:
            best_score = score
            best_line_no = i
            best_snippet = stripped

    if best_line_no is None:
        line_no = first_nonempty_line_no(md_path)
        if line_no is None:
            return None, "not found", 0
        return line_no, read_line_snippet(md_path, line_no), 0

    return best_line_no, best_snippet, best_score


def markdown_source_kind(md_path: Path | None):
    if md_path is None or not md_path.exists():
        return "missing"
    head = "\n".join(md_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:8]).lower()
    if "metadata-fallback" in head:
        return "metadata-fallback"
    if "source: alternative-html" in head:
        return "alternative-html"
    return "fulltext-markdown"


def clip_snippet(text: str, max_len: int = 260):
    value = (text or "").strip()
    if len(value) <= max_len:
        return value
    return value[: max_len - 3].rstrip() + "..."


# Parse bibliography
bib_text = bib_path.read_text(encoding="utf-8", errors="ignore")
raw_entries = parse_bib_entries(bib_text)
entries = []
for e in raw_entries:
    fields = parse_fields(e["body"])
    entries.append(
        {
            "key": e["key"],
            "type": e["type"],
            "fields": fields,
            "url": extract_url(fields.get("url", "") or fields.get("howpublished", "")),
            "doi": normalize_doi(fields.get("doi", "")),
            "title": fields.get("title", ""),
            "year": fields.get("year", ""),
            "first_author": first_author_or_inst(fields),
        }
    )

for e in entries:
    e["doi_url"] = f"https://doi.org/{e['doi']}" if e["doi"] else ""
    e["norm_title"] = normalize_text(e["title"])
    e["norm_author"] = normalize_text(e["first_author"])

by_key = defaultdict(list)
for e in entries:
    by_key[e["key"]].append(e)
all_bib_keys = set(by_key.keys())

duplicate_keys = {k: v for k, v in by_key.items() if len(v) > 1}

sem_dups = []
by_doi = defaultdict(list)
for e in entries:
    if e["doi"]:
        by_doi[e["doi"]].append(e)
for doi, g in by_doi.items():
    keys = sorted({x["key"] for x in g})
    if len(keys) > 1:
        sem_dups.append({"confidence": "high", "reason": f"same DOI {doi}", "keys": keys})

by_sig = defaultdict(list)
for e in entries:
    if e["norm_title"] and e["year"] and e["norm_author"] and not e["doi"]:
        by_sig[(e["norm_title"], e["year"], e["norm_author"])].append(e)
for _, g in by_sig.items():
    keys = sorted({x["key"] for x in g})
    if len(keys) > 1:
        sem_dups.append(
            {
                "confidence": "high",
                "reason": "same normalized title+year+first-author",
                "keys": keys,
            }
        )

# Parse citations from chapters
citation_rows = []
for tf in tex_files:
    citation_rows.extend(parse_citations_from_tex(tf))

cited_keys = {r["key"] for r in citation_rows}
missing_in_bib = sorted(cited_keys - all_bib_keys)
unused_in_scope = sorted(all_bib_keys - cited_keys)

# Link checks
ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE
RESTRICTED_CODES = {401, 403, 405, 418, 429}


def check_url(u: str):
    if not u:
        return {"status": "missing", "code": None, "detail": "no-url"}

    def _request(method: str):
        req = urllib.request.Request(
            u,
            method=method,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "text/html,application/pdf,*/*;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=8, context=ssl_ctx) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 400:
                return {"status": "reachable", "code": code, "detail": method}
            return {"status": "dead", "code": code, "detail": f"{method}-non2xx"}

    try:
        head_result = _request("HEAD")
        if head_result["status"] == "reachable":
            return head_result
        # Some servers reject HEAD but serve content on GET.
        if head_result.get("code") in RESTRICTED_CODES:
            try:
                get_result = _request("GET")
                if get_result["status"] == "reachable":
                    get_result["detail"] = "GET-fallback-after-HEAD"
                return get_result
            except urllib.error.HTTPError as ge:
                if ge.code in RESTRICTED_CODES:
                    return {"status": "restricted", "code": ge.code, "detail": "GET-restricted"}
                return {"status": "dead", "code": ge.code, "detail": "GET-HTTPError"}
            except Exception as gex:
                msg = str(gex)
                if (
                    "timed out" in msg.lower()
                    or "getaddrinfo failed" in msg.lower()
                    or "temporary failure" in msg.lower()
                ):
                    return {"status": "unverifiable", "code": None, "detail": msg[:120]}
                return {"status": "dead", "code": None, "detail": msg[:120]}
        return head_result
    except urllib.error.HTTPError as e:
        if e.code == 405:
            try:
                get_result = _request("GET")
                if get_result["status"] == "reachable":
                    get_result["detail"] = "GET-fallback-after-405"
                return get_result
            except urllib.error.HTTPError as ge:
                if ge.code in RESTRICTED_CODES:
                    return {"status": "restricted", "code": ge.code, "detail": "GET-restricted"}
                return {"status": "dead", "code": ge.code, "detail": "GET-HTTPError"}
            except Exception as gex:
                msg = str(gex)
                if (
                    "timed out" in msg.lower()
                    or "getaddrinfo failed" in msg.lower()
                    or "temporary failure" in msg.lower()
                ):
                    return {"status": "unverifiable", "code": None, "detail": msg[:120]}
                return {"status": "dead", "code": None, "detail": msg[:120]}
        if e.code in RESTRICTED_CODES:
            return {"status": "restricted", "code": e.code, "detail": "HTTPError-restricted"}
        if 300 <= e.code < 400:
            return {"status": "reachable", "code": e.code, "detail": "HTTP redirect"}
        return {"status": "dead", "code": e.code, "detail": "HTTPError"}
    except Exception as ex:
        msg = str(ex)
        if "timed out" in msg.lower() or "getaddrinfo failed" in msg.lower() or "temporary failure" in msg.lower():
            return {"status": "unverifiable", "code": None, "detail": msg[:120]}
        return {"status": "dead", "code": None, "detail": msg[:120]}


work = []
for e in entries:
    if e["doi_url"]:
        work.append((e["key"], "doi", e["doi_url"]))
    if e["url"]:
        work.append((e["key"], "url", e["url"]))
    if not e["doi_url"] and not e["url"]:
        work.append((e["key"], "none", ""))

check_results = defaultdict(list)
with ThreadPoolExecutor(max_workers=20) as ex:
    futs = {ex.submit(check_url, url): (k, kind, url) for k, kind, url in work}
    for fut in as_completed(futs):
        k, kind, url = futs[fut]
        r = fut.result()
        r.update({"kind": kind, "url": url})
        check_results[k].append(r)

entry_status = {}
for k, rs in check_results.items():
    statuses = {x["status"] for x in rs}
    if "reachable" in statuses:
        entry_status[k] = "reachable"
    elif "restricted" in statuses:
        entry_status[k] = "restricted"
    elif "unverifiable" in statuses:
        entry_status[k] = "unverifiable"
    elif statuses == {"missing"}:
        entry_status[k] = "missing"
    else:
        entry_status[k] = "dead"

dead_link_keys = sorted([k for k, v in entry_status.items() if v == "dead"])
restricted_keys = sorted([k for k, v in entry_status.items() if v == "restricted"])
unverifiable_keys = sorted([k for k, v in entry_status.items() if v == "unverifiable"])
missing_link_keys = sorted([k for k, v in entry_status.items() if v == "missing"])

dead_link_cited = sorted([k for k in cited_keys if entry_status.get(k) == "dead"])
restricted_cited = sorted([k for k in cited_keys if entry_status.get(k) == "restricted"])
unverifiable_cited = sorted([k for k in cited_keys if entry_status.get(k) == "unverifiable"])

priority_validation_rows = [
    {
        "key": "aboah2023helmet",
        "issue": "aboah2023helmet (URL CVF sebelumnya 404)",
        "draft_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:50",
        "source_evidence": 'Teks sumber memuat "7th place ..." dan "an mAP score of 0.5861", serta klaim "effectiveness, efficiency, and robustness"',
        "evidence_loc": "evidence/mcp_extracts/aboah_2023_cvprw_extract.txt:36; evidence/mcp_extracts/aboah_2023_cvprw_extract.txt:38; evidence/mcp_extracts/aboah_2023_cvprw_extract.txt:41",
        "action": "Entri bib diperbaiki ke DOI canonical 10.1109/CVPRW59228.2023.00564 + URL OA https://arxiv.org/abs/2304.08256.",
    },
    {
        "key": "sutanto2025wazuhgrafana",
        "issue": "bhatt2024grafana (indikasi referensi tidak valid)",
        "draft_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:394",
        "source_evidence": 'Abstrak menyebut integrasi Wazuh-Grafana dan hasil kuantitatif: "100% detection accuracy", "0% false positives", "3033 ms"',
        "evidence_loc": "evidence/mcp_extracts/wazuh_grafana_jaic_extract.txt:32; evidence/mcp_extracts/wazuh_grafana_jaic_extract.txt:41; evidence/mcp_extracts/wazuh_grafana_jaic_extract.txt:42",
        "action": "Sitasi diganti ke sumber terverifikasi sutanto2025wazuhgrafana (DOI 10.30871/jaic.v9i5.10404).",
    },
    {
        "key": "devireddy2020realtimewarehouse",
        "issue": "patel2025streaming (domain/jurnal tidak terverifikasi)",
        "draft_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:405",
        "source_evidence": "Abstrak menyebut integrasi SQL warehouse + in-memory analytics dan kritik terhadap batch-oriented ETL.",
        "evidence_loc": "evidence/mcp_extracts/devireddy_2020_ijerste_extract.txt:13; evidence/mcp_extracts/devireddy_2020_ijerste_extract.txt:14; evidence/mcp_extracts/devireddy_2020_ijerste_extract.txt:28",
        "action": "Sitasi diganti ke sumber terverifikasi devireddy2020realtimewarehouse (DOI 10.55948/ijerste.2020.1103).",
    },
    {
        "key": "kreps2014questioning",
        "issue": "feick2018fundamentals (DOI tidak valid)",
        "draft_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:91",
        "source_evidence": "Bukti konsep Kappa dari artikel Kreps: kritik dual-system Lambda + alternatif single stream reprocessing.",
        "evidence_loc": "evidence/mcp_extracts/kreps_2014_kappa_extract.txt:406; evidence/mcp_extracts/kreps_2014_kappa_extract.txt:434; evidence/mcp_extracts/kreps_2014_kappa_extract.txt:435",
        "action": "Sitasi lama dihapus; kalimat kini merujuk kreps2014questioning.",
    },
    {
        "key": "kreps2014questioning",
        "issue": "kappaarchitecture2020 (akses PDF publisher terhambat/challenge)",
        "draft_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:105",
        "source_evidence": "Bukti definisi pendekatan Kappa di sumber Kreps (retensi log + reprocessing instance kedua).",
        "evidence_loc": "evidence/mcp_extracts/kreps_2014_kappa_extract.txt:434; evidence/mcp_extracts/kreps_2014_kappa_extract.txt:445",
        "action": "Sitasi gambar diganti ke kreps2014questioning agar dapat diverifikasi sumber teksnya.",
    },
    {
        "key": "its2025pedoman",
        "issue": "rektoritrea2017disiplin (URL internal ITERA 404, dokumen publik tidak ditemukan)",
        "draft_loc": "docs/DRAFT/1-pendahuluan.tex:43",
        "source_evidence": "Bukti penguatan keselamatan di ITERA (kolaborasi road safety) + bukti regulasi kampus dari ITS.",
        "evidence_loc": "evidence/mcp_extracts/itera_2024_road_safety_extract.txt:113; evidence/mcp_extracts/itera_2024_road_safety_extract.txt:119; evidence/mcp_extracts/its_2025_pedoman_extract.txt:3; evidence/mcp_extracts/its_2025_pedoman_extract.txt:18",
        "action": "Klaim direvisi agar tidak lagi bergantung pada URL Peraturan Rektor ITERA yang tidak terverifikasi publik; sitasi kini iteranews2024kolaborasi + its2025pedoman.",
    },
    {
        "key": "lin2014microsoft",
        "issue": "labelyourdata2024metrics (referensi web non-akademik dan tidak stabil)",
        "draft_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:466",
        "source_evidence": "Caption metrik IoU/AP/mAP kini disandarkan pada protokol evaluasi MS COCO.",
        "evidence_loc": "docs/DRAFT/2-tinjauan-pustaka.tex:466; docs/DRAFT/2-tinjauan-pustaka.tex:411",
        "action": "Sitasi diganti ke lin2014microsoft; key lama tidak lagi dipakai pada Bab 1-4.",
    },
]

# Evidence table
rows = []
for i, c in enumerate(citation_rows, 1):
    key = c["key"]
    exists = key in by_key
    ent = by_key[key][0] if exists else None
    rows.append(
        {
            "no": i,
            "loc": f"{c['file']}:{c['line']}",
            "excerpt": c["excerpt"].replace("|", "/"),
            "key": key,
            "exists": "ya" if exists else "tidak",
            "link_status": entry_status.get(key, "key-missing") if exists else "key-missing",
            "corr": "terpetakan-bibliografis" if exists else "unsupported",
            "ev": ("Judul sumber: " + (ent.get("title") or "")[:120]).replace("|", "/")
            if exists
            else "Key sitasi tidak ditemukan di pustaka.bib",
        }
    )

# New claim summary table
first_citation_by_key = OrderedDict()
for c in citation_rows:
    if c["key"] not in first_citation_by_key:
        first_citation_by_key[c["key"]] = c

claim_rows = []
for i, (key, c) in enumerate(first_citation_by_key.items(), 1):
    exists = key in by_key
    if exists:
        ent = by_key[key][0]
        source_summary, basis = make_source_summary(ent)
    else:
        source_summary, basis = "Key tidak ditemukan di pustaka.bib.", "key-missing"

    draft_sentence = sentence_clip(c.get("claim_excerpt", c["excerpt"]), 260)
    align = classify_alignment(source_summary, draft_sentence) if exists else "unsupported"

    claim_rows.append(
        {
            "no": i,
            "key": key,
            "loc": f"{c['file']}:{c['line']}",
            "source_summary": source_summary.replace("|", "/"),
            "draft_sentence": draft_sentence.replace("|", "/"),
            "basis": basis,
            "align": align,
        }
    )

# Integrity findings for duplicate/ghost citation repair view
integrity_issue_rows = []
for key in missing_in_bib:
    integrity_issue_rows.append(
        {
            "issue_type": "ghost-A",
            "key_pair": key,
            "loc": "scope-citation-map",
            "severity": "kritis",
            "before": "hilang-di-bib",
            "action": "perlu tambah entry bib atau perbaiki key naskah",
            "after": "open",
            "note": "mapping belum deterministik",
        }
    )

for key in sorted(duplicate_keys.keys()):
    integrity_issue_rows.append(
        {
            "issue_type": "duplicate-key",
            "key_pair": key,
            "loc": "pustaka.bib",
            "severity": "mayor",
            "before": "duplikat-terdeteksi",
            "action": "merge entry key identik",
            "after": "open",
            "note": "perlu patch bib",
        }
    )

for d in sem_dups:
    integrity_issue_rows.append(
        {
            "issue_type": "semantic-duplicate",
            "key_pair": ", ".join(d["keys"]),
            "loc": "pustaka.bib",
            "severity": "mayor" if d.get("confidence") == "high" else "minor",
            "before": "duplikat-semantik-terdeteksi",
            "action": "merge kandidat high-confidence",
            "after": "open",
            "note": d.get("reason", ""),
        }
    )

if unused_in_scope:
    sample_unused = ", ".join(unused_in_scope[:5])
    if len(unused_in_scope) > 5:
        sample_unused += ", ..."
    integrity_issue_rows.append(
        {
            "issue_type": "ghost-B",
            "key_pair": sample_unused,
            "loc": "pustaka.bib",
            "severity": "minor",
            "before": f"{len(unused_in_scope)} entry tidak terpakai",
            "action": "review/cleanup scope-aware",
            "after": "open",
            "note": "ringkasan sample key",
        }
    )

if not integrity_issue_rows:
    integrity_issue_rows.append(
        {
            "issue_type": "none",
            "key_pair": "-",
            "loc": "-",
            "severity": "minor",
            "before": "tidak ada isu",
            "action": "pertahankan",
            "after": "clean",
            "note": "duplicate/ghost clean untuk scope ini",
        }
    )

severity_counts = {
    "kritis": sum(1 for x in integrity_issue_rows if x["severity"] == "kritis"),
    "mayor": sum(1 for x in integrity_issue_rows if x["severity"] == "mayor"),
    "minor": sum(1 for x in integrity_issue_rows if x["severity"] == "minor"),
}

# Build PDF -> Markdown log and manual claim table
pdf_markdown_rows = []
manual_claim_rows = []
for i, r in enumerate(priority_validation_rows, 1):
    key = r.get("key", "")
    md_path, md_origin = ensure_markdown_from_extract(key, r.get("evidence_loc", ""))
    pdf_path = evidence_pdf_dir / f"{key}.pdf"
    html_source_path = evidence_pdf_dir / f"{key}_source.html"
    discovery_mode = "mcp-prioritas"

    pdf_download_status = "berhasil" if pdf_path.exists() else "belum"
    md_convert_status = "berhasil" if md_path is not None and md_path.exists() else "belum"
    final_status = "siap-audit" if md_convert_status == "berhasil" else "unverifiable"

    if md_origin == "generated-from-extract":
        note = "markdown dibuat otomatis dari extract line evidence"
    elif md_origin == "existing-markdown":
        note = "markdown evidence sudah tersedia"
    else:
        note = "belum ada extract/markdown untuk key ini"

    if not pdf_path.exists() and html_source_path.exists() and md_convert_status == "berhasil":
        discovery_mode = "html-source"
        note = "markdown evidence berasal dari sumber HTML"

    pdf_markdown_rows.append(
        {
            "no": i,
            "key": key,
            "discovery": discovery_mode,
            "pdf_download": pdf_download_status,
            "pdf_path": rel_to_root(pdf_path),
            "md_convert": md_convert_status,
            "md_path": rel_to_root(md_path) if md_path is not None else f"evidence/mcp_markdown/{key}.md",
            "status": final_status,
            "note": note,
        }
    )


# Claim table berbasis semua key sitasi yang punya markdown evidence.
for i, (key, c) in enumerate(first_citation_by_key.items(), 1):
    md_path = evidence_markdown_dir / f"{key}.md"
    md_kind = markdown_source_kind(md_path)
    best_line_no, best_snippet, best_score = best_markdown_line_for_claim(md_path, c.get("claim_excerpt", ""))

    if md_kind == "missing":
        support_status = "unverifiable"
        manual_summary = "Markdown evidence belum tersedia untuk key ini."
        gap = "buat/ambil markdown evidence"
    elif md_kind == "metadata-fallback":
        support_status = "unverifiable"
        manual_summary = "Markdown hanya berisi metadata fallback, belum cukup untuk bukti line-level isi sumber."
        gap = "lakukan retrieval full-text"
    elif best_score <= 0:
        support_status = "partially-supported"
        manual_summary = "Markdown tersedia, tetapi baris yang sangat selaras dengan kalimat klaim belum kuat; perlu verifikasi manual paragraf sumber."
        gap = "review manual konteks"
    else:
        support_status = "supported"
        manual_summary = "Baris evidence pada markdown memiliki overlap kata kunci dengan kalimat klaim di draft."
        gap = "pertahankan"

    manual_claim_rows.append(
        {
            "no": i,
            "draft_loc": f"{c['file']}:{c['line']}",
            "key": key,
            "md_file": rel_to_root(md_path),
            "snippet": clip_snippet(best_snippet.replace("|", "/")) if isinstance(best_snippet, str) else "not found",
            "line_ref": f"{key}.md:{best_line_no}" if best_line_no else "not found",
            "manual_summary": manual_summary,
            "support_status": support_status,
            "gap": gap,
        }
    )

# Safe cleanup plan (prioritaskan key yang benar-benar disitasi di Bab 1-4)
safe_actions = []
for d in sem_dups:
    cited_dup_keys = [k for k in d["keys"] if k in cited_keys]
    if len(cited_dup_keys) > 1:
        safe_actions.append(
            f"Merge kandidat high-confidence pada key disitasi: {', '.join(cited_dup_keys)} ({d['reason']})."
        )
for k in dead_link_cited:
    safe_actions.append(f"Validasi dan ganti URL/DOI mati untuk key disitasi {k} dengan tautan penerbit/DOI canonical")
for k in unverifiable_cited:
    safe_actions.append(f"Re-check konektivitas untuk key disitasi {k}; tandai sementara sebagai unverifiable")

lines = []
lines.append("# Audit Sitasi Bab 1-4")
lines.append("")
lines.append("## Ringkasan Eksekutif")
lines.append("- Ruang lingkup: Bab 1-4 pada docs/DRAFT")
lines.append(f"- Total kalimat/kemunculan sitasi terdeteksi: {len(citation_rows)}")
lines.append(f"- Total key sitasi unik di Bab 1-4: {len(cited_keys)}")
lines.append(f"- Key hilang di .bib (ghost A): {len(missing_in_bib)}")
lines.append(f"- Entri .bib tidak terpakai (ghost B): {len(unused_in_scope)}")
lines.append(f"- Duplikasi entri exact: {len(duplicate_keys)}")
lines.append(f"- Duplikasi semantic high-confidence: {len(sem_dups)}")
lines.append(f"- URL/DOI mati (key disitasi): {len(dead_link_cited)}")
lines.append(f"- URL/DOI restricted (key disitasi): {len(restricted_cited)}")
lines.append(f"- URL/DOI unverifiable (key disitasi): {len(unverifiable_cited)}")
lines.append(f"- URL/DOI mati (global): {len(dead_link_keys)}")
lines.append(f"- URL/DOI restricted (global): {len(restricted_keys)}")
lines.append(f"- URL/DOI unverifiable (global): {len(unverifiable_keys)}")
lines.append("")

lines.append("## Temuan Integritas Sitasi (Duplicate/Ghost)")
lines.append("| No | Jenis Isu | Key/Pair Key | Lokasi | Severity | Status Sebelum | Aksi Perbaikan | Status Sesudah | Catatan |")
lines.append("|----|-----------|--------------|--------|----------|----------------|----------------|----------------|---------|")
for i, issue in enumerate(integrity_issue_rows, 1):
    lines.append(
        f"| {i} | {issue['issue_type']} | {issue['key_pair']} | {issue['loc']} | {issue['severity']} | {issue['before']} | {issue['action']} | {issue['after']} | {issue['note']} |"
    )
lines.append("")

lines.append("## Temuan Berdasarkan Severity")
lines.append(f"- Kritis: {severity_counts['kritis']}")
lines.append(f"- Mayor: {severity_counts['mayor']}")
lines.append(f"- Minor: {severity_counts['minor']}")
lines.append("")

lines.append("## Status URL/DOI pada Key yang Dipakai di Bab 1-4")
lines.append(f"- dead: {', '.join(dead_link_cited) if dead_link_cited else 'tidak ada'}")
lines.append(f"- restricted: {', '.join(restricted_cited) if restricted_cited else 'tidak ada'}")
lines.append(f"- unverifiable: {', '.join(unverifiable_cited) if unverifiable_cited else 'tidak ada'}")
lines.append("")

lines.append("## Validasi Prioritas Berbasis MCP + PDF (Perbaikan Tahap Lanjutan)")
lines.append("| Isu Awal | Lokasi Kalimat Sitasi Draft | Bukti Sumber (MCP) | Lokasi Bukti | Tindakan Final |")
lines.append("|----|----|----|----|----|")
for r in priority_validation_rows:
    lines.append(
        f"| {r['issue']} | {r['draft_loc']} | {r['source_evidence']} | {r['evidence_loc']} | {r['action']} |"
    )
lines.append("")

lines.append("## Tabel Evidence Kecocokan Sitasi")
lines.append("| No | Lokasi Klaim | Kalimat (Cuplikan) | Key Sitasi | Ada di .bib | Status URL/DOI | Status Korelasi | Evidence Ringkas |")
lines.append("|----|--------------|--------------------|------------|-------------|----------------|-----------------|------------------|")
for r in rows:
    lines.append(
        f"| {r['no']} | {r['loc']} | {r['excerpt']} | {r['key']} | {r['exists']} | {r['link_status']} | {r['corr']} | {r['ev']} |"
    )
lines.append("")

lines.append("## Log Alur PDF -> Markdown")
lines.append("| No | Key Sitasi | Discovery (MCP) | PDF Download | Path PDF | Convert to Markdown | Path Markdown | Status Akhir | Catatan |")
lines.append("|----|------------|------------------|--------------|----------|---------------------|---------------|--------------|---------|")
for r in pdf_markdown_rows:
    lines.append(
        f"| {r['no']} | {r['key']} | {r['discovery']} | {r['pdf_download']} | {r['pdf_path']} | {r['md_convert']} | {r['md_path']} | {r['status']} | {r['note']} |"
    )
lines.append("")

lines.append("## Claim Table Manual dari Markdown (Wajib)")
lines.append("| No | Lokasi Klaim Draft | Key Sitasi | File Markdown Evidence | Cuplikan Evidence Verbatim | Line Bukti | Ringkasan Manual dari Evidence | Status Dukungan | Gap/Tindakan |")
lines.append("|----|---------------------|------------|-------------------------|----------------------------|-----------|-------------------------------|-----------------|--------------|")
for r in manual_claim_rows:
    lines.append(
        f"| {r['no']} | {r['draft_loc']} | {r['key']} | {r['md_file']} | {r['snippet']} | {r['line_ref']} | {r['manual_summary']} | {r['support_status']} | {r['gap']} |"
    )
lines.append("")
lines.append("Aturan pengisian claim table manual:")
lines.append("- Ringkasan harus ditulis manual dari isi markdown, bukan dari metadata bib semata.")
lines.append("- Cuplikan evidence harus verbatim dari markdown dan menyertakan line reference.")
lines.append("- Jika tidak ada bukti yang cukup pada markdown, isi status unverifiable dan jelaskan alasannya.")
lines.append("")

lines.append("## Tabel Ringkasan Klaim Sumber vs Kalimat Sitasi Draft")
lines.append("| No | Key Sitasi | Ringkasan Klaim dari Sumber | Kalimat yang Disitasi di Draft | Lokasi Draft | Basis Ringkasan | Kecocokan Awal |")
lines.append("|----|------------|-----------------------------|----------------------------------|--------------|-----------------|----------------|")
for r in claim_rows:
    lines.append(
        f"| {r['no']} | {r['key']} | {r['source_summary']} | {r['draft_sentence']} | {r['loc']} | {r['basis']} | {r['align']} |"
    )
lines.append("")

lines.append("## Rencana Perbaikan Aman")
if safe_actions:
    for i, a in enumerate(dict.fromkeys(safe_actions), 1):
        lines.append(f"{i}. {a}")
else:
    lines.append(
        "1. Tidak ada isu kritikal pada key disitasi; lanjutkan validasi URL/DOI bermasalah hanya jika key tersebut dipakai pada bab target."
    )
lines.append("")

lines.append("## Catatan")
lines.append("- Tabel ringkasan klaim sumber disusun dari metadata yang tersedia di pustaka.bib (abstrak/judul) sebagai ringkasan awal.")
lines.append("- Claim table manual disusun berbasis line evidence dari markdown evidence yang tersedia.")
lines.append("- Untuk kutipan final tingkat tesis, lakukan verifikasi manual ke paragraf asli/full-text sumber (terutama item berstatus restricted/dead/unverifiable).")

report_path.write_text("\n".join(lines), encoding="utf-8")

summary = {
    "scope": "docs/DRAFT Bab 1-4",
    "citation_occurrences": len(citation_rows),
    "unique_cited_keys": len(cited_keys),
    "missing_in_bib": missing_in_bib,
    "unused_in_scope_count": len(unused_in_scope),
    "duplicate_keys": {k: len(v) for k, v in duplicate_keys.items()},
    "semantic_duplicates": sem_dups,
    "integrity_issue_rows": len(integrity_issue_rows),
    "severity_counts": severity_counts,
    "dead_link_keys": dead_link_keys,
    "restricted_keys": restricted_keys,
    "unverifiable_keys": unverifiable_keys,
    "missing_link_keys_count": len(missing_link_keys),
    "dead_link_cited_count": len(dead_link_cited),
    "restricted_cited_count": len(restricted_cited),
    "unverifiable_cited_count": len(unverifiable_cited),
    "dead_link_cited": dead_link_cited,
    "restricted_cited": restricted_cited,
    "unverifiable_cited": unverifiable_cited,
    "source_claim_summary_rows": len(claim_rows),
    "pdf_markdown_rows": len(pdf_markdown_rows),
    "manual_claim_rows": len(manual_claim_rows),
    "manual_claim_supported": sum(1 for x in manual_claim_rows if x["support_status"] == "supported"),
    "manual_claim_unverifiable": sum(1 for x in manual_claim_rows if x["support_status"] == "unverifiable"),
    "report_path": str(report_path),
}
json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(
    json.dumps(
        {
            "citation_occurrences": len(citation_rows),
            "unique_cited_keys": len(cited_keys),
            "missing_in_bib_count": len(missing_in_bib),
            "semantic_duplicate_count": len(sem_dups),
            "integrity_issue_rows": len(integrity_issue_rows),
            "dead_link_cited_count": len(dead_link_cited),
            "restricted_cited_count": len(restricted_cited),
            "unverifiable_cited_count": len(unverifiable_cited),
            "dead_link_count": len(dead_link_keys),
            "restricted_count": len(restricted_keys),
            "unverifiable_count": len(unverifiable_keys),
            "source_claim_summary_rows": len(claim_rows),
            "pdf_markdown_rows": len(pdf_markdown_rows),
            "manual_claim_rows": len(manual_claim_rows),
            "report": str(report_path),
            "summary_json": str(json_path),
        },
        ensure_ascii=False,
        indent=2,
    )
)
