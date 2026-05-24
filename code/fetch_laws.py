"""Download consolidated Swiss federal laws from Fedlex as Akoma Ntoso XML.

Deterministic, no hardcoded ELIs: for each SR number we ask the Fedlex SPARQL
endpoint for the consolidation in force today, read its RDF to find the public
XML file URL, download it, and verify the law identity before saving to
data/raw/articles/RS-<sr>-<ddmmyyyy>-<LANG>.xml (the convention build_index.py globs).

Run from the repo root or code/:  python code/fetch_laws.py
"""
from __future__ import annotations

import datetime as dt
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

SPARQL = "https://fedlex.data.admin.ch/sparqlendpoint"
UA = "epfl-mnlp-g64/1.0 (legal RAG corpus build)"

# Every law in the retrieval corpus (must match build_index.py's LAWS). Used to
# verify presence / fetch what's missing.
CORPUS_SR = ["220", "173.110", "311.0", "312.0"]
# Default download set for `python code/fetch_laws.py` (CO/SR-220 is committed).
SR_NUMBERS = ["173.110", "311.0", "312.0"]
LANGS = ["fr", "de", "it"]

ARTICLES_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "articles"


def _get(url: str, accept: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def resolve_consolidation(sr: str) -> str:
    """Return the ELI URI of the consolidation of *sr* in force today."""
    today = dt.date.today().isoformat()
    query = f"""
    PREFIX jolux: <http://data.legilux.public.lu/resource/ontology/jolux#>
    PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
    SELECT ?consol ?dateApp WHERE {{
      ?abstract a jolux:ConsolidationAbstract ;
                jolux:classifiedByTaxonomyEntry ?entry .
      ?entry skos:notation ?notation .
      FILTER(STR(?notation) = "{sr}")
      ?consol jolux:isMemberOf ?abstract ;
              jolux:dateApplicability ?dateApp .
      FILTER(?dateApp <= "{today}"^^<http://www.w3.org/2001/XMLSchema#date>)
    }} ORDER BY DESC(?dateApp) LIMIT 1
    """
    url = SPARQL + "?" + urllib.parse.urlencode({"query": query})
    data = _get(url, "application/sparql-results+json").decode("utf-8")
    m = re.search(r'"consol"\s*:\s*\{[^}]*"value"\s*:\s*"([^"]+)"', data)
    if not m:
        raise RuntimeError(f"no consolidation found for SR {sr}")
    return m.group(1)  # e.g. https://fedlex.data.admin.ch/eli/cc/27/317_321_377/20260101


def public_xml_url(consol_uri: str, lang: str) -> str:
    """Read the manifestation RDF and return the public filestore XML URL."""
    ttl = _get(f"{consol_uri}/{lang}/xml", "text/turtle").decode("utf-8")
    # jolux:isExemplifiedBy is the public file; isExemplifiedByPrivate/wasExemplifiedBy are not.
    m = re.search(
        r"jolux:isExemplifiedBy\s+<(https://fedlex\.data\.admin\.ch/filestore/[^>]+\.xml)>",
        ttl,
    )
    if not m:
        raise RuntimeError(f"no public XML file in manifestation {consol_uri}/{lang}/xml")
    return m.group(1)


def fetch(sr_numbers) -> None:
    """Download each SR number (all languages) into ARTICLES_DIR, verifying identity."""
    ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    for sr in sr_numbers:
        consol = resolve_consolidation(sr)
        date_compact = consol.rstrip("/").rsplit("/", 1)[-1]  # YYYYMMDD
        d = dt.datetime.strptime(date_compact, "%Y%m%d").strftime("%d%m%Y")
        print(f"SR {sr}: {consol}  (in force {date_compact})")
        for lang in LANGS:
            xml_url = public_xml_url(consol, lang)
            content = _get(xml_url, "application/xml")
            frbr = re.search(rb'FRBRnumber value="([^"]*)"', content[:2000])
            got = frbr.group(1).decode() if frbr else "?"
            if got != sr:
                print(f"  [{lang}] WARNING FRBRnumber={got} != {sr}; skipping save")
                continue
            out = ARTICLES_DIR / f"RS-{sr}-{d}-{lang.upper()}.xml"
            out.write_bytes(content)
            print(f"  [{lang}] {len(content):>9} bytes  FRBR={got} -> {out.name}")


def main() -> int:
    fetch(SR_NUMBERS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
