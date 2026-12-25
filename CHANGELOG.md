# Changelog

## 0.1.6

- Bind generated benchmark rows and direct trajectory replays to a SHA-256 digest of the normalized ATIF capture. Reject changed content, duplicate trajectory IDs, and unbound legacy dataset rows; rebuild prior datasets before scoring.
- Reject partial captures before direct benchmark construction and again at replay time. Incomplete capture kind declarations or malformed partial flags cannot bypass the check.
- Require mode names to be single filename components before resolving trusted check/prompt files. Reject duplicate runtime modes and traversal names before loading check code.

## 0.1.5

- Reject duplicate annotation IDs, duplicate failure-mode names and dangling annotation references before building benchmarks.
- Treat positive notes whose evidence no longer resolves as unlabeled, not verified negatives. Deleting a note clears its mode reference and checked marker.
- Escape annotation/suggestion identifiers and reject malformed graph coordinates in the review UI; restrict both review pages to hash-pinned scripts and same-origin resources.
- Do not cache or automatically restore private notes in browser local storage. Server-side review files remain the source of truth; old browser backups are left untouched.

## 0.1.4

- Reject unsafe Claude session IDs before creating private temporary directories.
- Fail closed on duplicate trajectory identities in in-memory normalization, matching disk conversion.
- Link offline diagnostic-to-review workflow and update all install/capture version references.
