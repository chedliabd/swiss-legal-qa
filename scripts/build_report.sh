#!/usr/bin/env bash
# docs/report.md -> docs/report.pdf (pandoc for the HTML, headless Chrome for the PDF). Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../docs"
pandoc report.md -f markdown -t html5 --standalone --self-contained --resource-path=. -c report.css \
  --metadata title="Swiss legal QA: project report" --metadata lang=en -V pagetitle="Swiss legal QA: project report" -o /tmp/swiss_report.html
# the pandoc title block would repeat the h1: drop it
python3 - <<'PY'
import re
p="/tmp/swiss_report.html"; s=open(p).read()
s=re.sub(r'<header id="title-block-header">.*?</header>','',s,flags=re.S); open(p,"w").write(s)
PY
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/report.pdf" "file:///tmp/swiss_report.html" 2>/dev/null
echo "written docs/report.pdf"
