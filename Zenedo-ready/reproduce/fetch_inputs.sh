#!/usr/bin/env bash
# Download both corpora into inputs/ and verify their digests.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p inputs

PHIUSIIL_URL="https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
PHIUSIIL_SHA="0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
CONTROL_URL="https://raw.githubusercontent.com/MOSTAFA1172m/Phishing-detection-using-Neural-Networks/main/dataset_phishing.csv"
CONTROL_SHA="21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c"

fetch () {   # url, destination, expected digest
  if [ -f "$2" ] && [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$3" ]; then
    echo "already present and verified: $2"; return
  fi
  echo "downloading $2"
  curl -sS -L -o "$2" "$1"
  got=$(sha256sum "$2" | cut -d' ' -f1)
  if [ "$got" != "$3" ]; then
    echo "DIGEST MISMATCH for $2" >&2
    echo "  expected $3" >&2
    echo "  got      $got" >&2
    echo "The upstream file has changed. Do not proceed: the study is defined on the" >&2
    echo "digest above, and results from a different file are not comparable." >&2
    exit 1
  fi
  echo "verified: $2"
}

fetch "$PHIUSIIL_URL" inputs/phiusiil.zip        "$PHIUSIIL_SHA"
fetch "$CONTROL_URL"  inputs/control_corpus.csv  "$CONTROL_SHA"
echo
echo "both inputs verified."
echo "The control corpus is redistributed from a third-party mirror; the canonical"
echo "source is Mendeley doi:10.17632/c2gw7fy2j4 (CC BY 4.0), which requires a browser."
