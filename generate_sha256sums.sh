#!/bin/bash
# Run this script from the FRAISED_Artifacts directory to generate SHA256SUMS.txt
# Usage: cd FRAISED_Artifacts && bash generate_sha256sums.sh

echo "Generating SHA256 checksums..."

find . -type f \
    ! -name "SHA256SUMS.txt" \
    ! -name "generate_sha256sums.sh" \
    ! -path "./.venv/*" \
    ! -path "./__pycache__/*" \
    ! -name "*.pyc" \
    | sort \
    | xargs sha256sum > SHA256SUMS.txt

echo "Done. Checksums written to SHA256SUMS.txt"
echo "$(wc -l < SHA256SUMS.txt) files checksummed."
