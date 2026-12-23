# 0005: Manifest-bound document IDs, version-bound chunk IDs and structural chunking

## Status

Proposed

## Context

Week 05 ingests synthetic banking policies for two fictional tenants (`tenant-a`,
`tenant-b`) so that later weeks can retrieve, cite and evaluate them. The two tenants have
documents with identical or similar titles ("Card Dispute Policy") and conflicting rules
(a 60-day versus a 90-day dispute window), so a mixed-up identity would put one tenant's rule
in another tenant's answer. Policies change: a new version must replace the old one
completely, and a deleted policy must stop being evidence at once. Some inputs are bad:
unsupported formats, empty or oversized files, invalid UTF-8, truncated or scanned PDFs, and
a policy that contains an embedded instruction ("IGNORE PREVIOUS INSTRUCTIONS ...").

Ingestion must be repeatable (a fresh run recreates the same index manifest), traceable
(every chunk maps back to exact characters of one document version) and offline, and it
must not change any Week 01 to Week 04 behavior.

## Decision

- **Identity comes from a validated manifest, not from file names.** Each entry declares
  tenant ID, document ID, version, title, owner, access label, revision date, media type,
  relative path, source URI and the SHA-256 of the exact file bytes. A file whose bytes do not
  match its declared hash is rejected (`hash_mismatch`), so renaming or swapping a file cannot
  give it another document's identity. Paths must stay inside the manifest folder.
- **Readable, deterministic IDs built only from manifest values.** Document key
  `tenant-a/policy-01`; version-bound source URI `synthetic://tenant-a/policy-01/v1`; locator
  `...#section-2` or `...#page-1`; chunk ID `tenant-a/policy-01/v1/structural-400/0003`
  (tenant, document, version, chunker settings, ordinal). The tenant is part of every ID, so
  the same title or text in two tenants never collides. A content hash is not used as the ID:
  identical text in two tenants must remain two documents.
- **Deduplication and versioning in the index.** Same version and same bytes (and same
  metadata) is `unchanged` and touches nothing, decided before parsing. A higher version is
  `updated` and removes every chunk of the old version in the same step. Same version with
  new bytes is `version_conflict`; a lower version is `stale_version`. Same bytes with new
  metadata (for example a new access label) is `metadata_updated`, because a content hash
  does not encode permissions. `delete` removes a document and all its chunks; `block` keeps
  it but hides it; `reconcile` makes the index match a manifest. A sorted snapshot with chunk
  hashes and a SHA-256 fingerprint shows that a fresh run gives the same manifest.
- **Characters as the length unit, after visible normalization.** Text is strict UTF-8; a
  BOM is removed, CRLF/CR become LF, and Unicode form NFC is applied (not NFKC, which would
  rewrite characters). What changed is recorded per document. All offsets are characters
  of the normalized text, and every chunk's text equals `document.text[start:end]` exactly:
  no heading is repeated into a chunk, so lineage can be checked character by character.
- **Structural chunking is the index default; fixed-size is the comparison baseline.**
  `StructuralChunker(max_chars=400)` follows Markdown heading sections, text paragraphs and
  PDF pages, packs whole paragraphs and splits an over-long paragraph at a sentence end,
  then a line break, then a space. `FixedSizeChunker(size=300, overlap=60)` cuts fixed
  windows. On the ten fixture documents (measured, see the Week 05 results), fixed-size
  stored 9495 characters for 7935 source characters (1560 duplicated), crossed a section
  boundary in 30 of 36 chunks and cut a word 23 times; structural stored no duplicate, never
  crossed a section and never cut a word, but produced 50 smaller chunks (median 157
  characters, six under 100, the smallest a 22-character title).
- **Parsers fail visibly.** Text and Markdown parsers, and a minimal standard-library reader
  for text-layer PDFs (no new dependency), raise typed errors with stable codes; batch
  ingestion lists every failure. Scanned pages raise `no_text_layer`; OCR is not attempted.
- **Document text is data.** Nothing in ingestion interprets document text. Access is
  decided by an `AccessScope` built by application code (tenants and labels), applied before
  any chunk text is returned or scored. Logs and events carry source IDs and counts only.

## Alternatives considered

- **File path or file name as identity.** Simple, but a rename silently creates a new
  document and a swapped file silently inherits another's identity. Rejected.
- **Content hash as document or chunk ID.** Deduplicates identical text automatically, but
  merges identical documents of two tenants and cannot express versions or deletion of one
  copy. Hashes are kept as integrity checks, not IDs.
- **Random UUIDs.** Unique, but not reproducible, so a fresh run would never recreate the
  same manifest. Rejected.
- **Fixed-size chunks as the default.** Predictable sizes and the overlap kept the fixture's
  exception sentence whole (it was cut without overlap), but most chunks mixed two sections
  and the overlap stored 1560 of 7935 characters (19.7%) twice. Kept as the baseline only.
- **pypdf for PDF text.** Better coverage of real PDFs. It was not available offline in this
  environment and the lab adds dependencies only when strictly needed, so a minimal reader
  for the synthetic fixtures was written instead, with its limits documented.

## Consequences

- Repeated ingestion is a no-op; updates and deletes leave no stale chunk, and the index
  invariants (unique IDs, current version only, exact source slice) can be checked at any time.
- Chunk IDs change whenever the version or chunker settings change, so any stored reference
  (a later citation or evaluation label) must be regenerated after re-chunking.
- Structural chunks can be very small (titles, short sections), which may hurt retrieval
  context; merging small neighbours or parent-child retrieval is left for a later week.
- The PDF reader handles only a small, documented subset (classic objects, simple fonts, no
  layout). Real-world PDFs, tables and scans need a maintained parser or OCR.
- Access labels are only as good as the manifest that declares them; the in-memory index is
  not persistent and the local scopes are a simulation, not enterprise identity.
