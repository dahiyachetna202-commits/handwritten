#!/usr/bin/env bash
# Download the three cohort archives and verify checksums.
# Only files that may be redistributed under CC BY 4.0 (DARWIN + PDS-77
# processed characteristics) are fetched by this script. NewHandPD must
# be downloaded by the user from its maintainers' page; see the main
# README for the exact URL.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/raw data/processed

echo "[00] Downloading DARWIN (UCI Machine Learning Repository, CC BY 4.0)..."
DARWIN_URL="https://archive.ics.uci.edu/static/public/732/darwin.zip"
curl -L -o data/raw/darwin.zip "$DARWIN_URL"
unzip -o -q data/raw/darwin.zip -d data/raw/darwin

echo "[00] Downloading PDS-77 (UCI, CC BY 4.0)..."
PDS77_URL="https://archive.ics.uci.edu/static/public/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet.zip"
curl -L -o data/raw/pds77.zip "$PDS77_URL"
unzip -o -q data/raw/pds77.zip -d data/raw/pds77

echo "[00] NewHandPD requires manual download from"
echo "     https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/"
echo "     Place the archive at data/raw/newhandpd.zip then rerun 'make features'."

echo "[00] Verifying checksums..."
python -m hwssdcl.data.download __verify__ \
    data/checksums.sha256 \
    data

echo "[00] Done."
