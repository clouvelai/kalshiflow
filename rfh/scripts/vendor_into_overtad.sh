#!/usr/bin/env bash
# Copy the RFH reference package into Overtad (placard) as placard.rfh, with the spec.
# Railway builds only /placard, so Overtad carries its own copy. Run after changing rfh/python/rfh.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dest="$here/../placard/src/placard/rfh"
rm -rf "$dest"
mkdir -p "$dest/schemas"
cp "$here"/python/rfh/*.py "$dest/"
cp "$here"/python/rfh/schemas/*.json "$dest/schemas/"
cp "$here/SPEC.md" "$dest/SPEC.md"
printf '%s\n' "Vendored from rfh/python/rfh by rfh/scripts/vendor_into_overtad.sh. Edit there, then re-run it." > "$dest/VENDORED.txt"
echo "vendored into $dest"
