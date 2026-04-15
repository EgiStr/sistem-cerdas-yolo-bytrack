---
name: citation-source-enrichment
description: Add original, relevant citations, create or clean BibTeX entries, and map claims to line evidence using MCP paper-research without hallucination.
argument-hint: Provide manuscript path(s), .bib path, and target claim(s) or paragraph(s) to strengthen.
---

# Citation Source Enrichment

Add real references for weak or missing claims and keep every change audit-ready.

Start from target claims, retrieve sources via MCP, then add citation keys and BibTeX entries conservatively.

<HARD-GATE>
Never invent references. Never write DOI, title, author, year, or venue unless verified from retrieval output. Never mark a claim as `supported` without valid line evidence.
</HARD-GATE>

## Checklist

You MUST complete these steps in order:

1. **Find target claims** - select claims with weak or missing citations.
2. **Search sources** - run discovery with MCP paper-search.
3. **Collect evidence** - download PDF and read/convert to markdown.
4. **Verify metadata** - match title, author, year, and DOI.
5. **Add citation keys** - insert keys in the exact claim sentence.
6. **Update `.bib` safely** - create new entries or clean existing entries.
7. **Record line evidence** - fill manual claim table with line references.
8. **Run safety check** - mark `unverifiable` when evidence is insufficient.

## Required MCP Sequence

Minimum sequence per candidate source:

1. `search_papers`
2. `get_crossref_paper_by_doi` (if DOI exists)
3. `search_unpaywall` (check OA)
4. `download_with_fallback` (`use_scihub=false`)
5. `read` or convert to markdown evidence

If retrieval fails completely, do not force the claim. Record `unverifiable` with technical reason.

## BibTeX Rules

1. Use stable key naming (`lastnameYYYYshorttitle`) or repository convention.
2. Fill required fields for each BibTeX type.
3. Use canonical DOI format when available.
4. No exact duplicate keys.
5. Do not merge medium/low-confidence semantic duplicates without confirmation.

## Claim Mapping Rules

1. Every factual claim must have at least one line evidence.
2. Evidence must be concise and faithful to source text.
3. Line evidence format: `path/file.md:Lxx`.
4. Allowed statuses: `supported`, `partially-supported`, `unsupported`, `unverifiable`.

## Output Contract

Always return:
1. Citation change summary.
2. Added/updated citation keys.
3. `.bib` changes (`before -> after`).
4. Manual claim table with line evidence.
5. List of `unverifiable` items (if any).

## Definition of Done

Complete when:
1. Target claims have valid citations or explicit `unverifiable` status.
2. New `.bib` entries are valid and non-duplicate.
3. Manual claim table includes line evidence for all priority claims.
4. No fabricated source metadata appears in output.
