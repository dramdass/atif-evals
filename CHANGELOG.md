# Changelog

## 0.1.5

- Reject duplicate annotation IDs, duplicate failure-mode names and dangling annotation references before building benchmarks.
- Treat positive notes whose evidence no longer resolves as unlabeled, not verified negatives. Deleting a note clears its mode reference and checked marker.
- Escape annotation/suggestion identifiers and reject malformed graph coordinates in the review UI; restrict both review pages to hash-pinned scripts and same-origin resources.
- Do not cache or automatically restore private notes in browser local storage. Server-side review files remain the source of truth; old browser backups are left untouched.

## 0.1.4

- Reject unsafe Claude session IDs before creating private temporary directories.
- Fail closed on duplicate trajectory identities in in-memory normalization, matching disk conversion.
- Link offline diagnostic-to-review workflow and update all install/capture version references.
