#!/usr/bin/env bash
# docs/report.tex -> docs/report.pdf with a LaTeX engine (tectonic, xelatex or pdflatex, whichever is installed).
# docs/report.md is a plain-text copy of the same report for reading on GitHub; the LaTeX file is the source of the PDF.
set -euo pipefail
cd "$(dirname "$0")/../docs"
if   command -v tectonic >/dev/null; then tectonic -X compile report.tex
elif command -v xelatex  >/dev/null; then xelatex -interaction=nonstopmode report.tex >/dev/null && xelatex -interaction=nonstopmode report.tex >/dev/null
elif command -v pdflatex >/dev/null; then pdflatex -interaction=nonstopmode report.tex >/dev/null && pdflatex -interaction=nonstopmode report.tex >/dev/null
else echo "no LaTeX engine found: install tectonic (brew install tectonic) or MacTeX"; exit 1; fi
rm -f report.aux report.log report.out
echo "written docs/report.pdf"
