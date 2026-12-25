#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
[ "$#" -eq 0 ] || { echo "Offline audit only. No arguments accepted." >&2; exit 2; }
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
"${PYTHON:-python3}" scripts/audit.py > "$tmp"
diff -u evidence/summary.json "$tmp"
echo "Archive hashes and paired summary verified."
"${PYTHON:-python3}" scripts/check_paper.py
"${PYTHON:-python3}" scripts/variant_audit.py > "$tmp.variant"
grep -q '"all_negative_fixtures_rejected": true' "$tmp.variant"
rm -f "$tmp.variant"
