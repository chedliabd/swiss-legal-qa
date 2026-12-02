"""Download consolidated Swiss federal laws from Fedlex as Akoma Ntoso XML.

Deterministic, no hardcoded ELIs: for each SR number we ask the Fedlex SPARQL
endpoint for the consolidation in force today, read its RDF to find the public
XML file URL, download it, and verify the law identity before saving to
data/raw/fedlex/RS-<sr>-<ddmmyyyy>-<LANG>.xml (the convention corpus/indexing.py globs).

The laws to download are the registry in ``corpus/laws.py`` (20 laws x FR/DE/IT). The XML is
committed to the repository, together with ``MANIFEST.json`` (which consolidation each file is,
when it was downloaded, its size and sha256), so a rebuild never depends on today's Fedlex.

Run:
    python -m swiss_legal_qa.corpus.fedlex                # download only the laws that are missing
    python -m swiss_legal_qa.corpus.fedlex --refresh      # re-download all (new consolidations!)
    python -m swiss_legal_qa.corpus.fedlex --manifest     # rewrite MANIFEST.json from the files on disk
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request

from ..config import FEDLEX_DIR
from .laws import LANGS as _LANGS
from .laws import SELECTED_SR

SPARQL = "https://fedlex.data.admin.ch/sparqlendpoint"
UA = "swiss-legal-qa/1.0 (legal RAG corpus build)"

CORPUS_SR = list(SELECTED_SR)     # every law of the retrieval corpus (registry order)
SR_NUMBERS = CORPUS_SR            # default download set
LANGS = list(_LANGS)
MANIFEST_PATH = FEDLEX_DIR / "MANIFEST.json"

ARTICLES_DIR = FEDLEX_DIR  # alias kept for older notebooks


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


def present(sr: str) -> bool:
    """True if the XML of *sr* exists on disk in every language."""
    return all(any(ARTICLES_DIR.glob(f"RS-{sr}-*-{lang.upper()}.xml")) for lang in LANGS)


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
            for old in ARTICLES_DIR.glob(f"RS-{sr}-*-{lang.upper()}.xml"):
                old.unlink()                      # one consolidation per law and language
            out = ARTICLES_DIR / f"RS-{sr}-{d}-{lang.upper()}.xml"
            out.write_bytes(content)
            print(f"  [{lang}] {len(content):>9} bytes  FRBR={got} -> {out.name}")
    write_manifest()


def write_manifest() -> dict:
    """Describe the XML files on disk: law, consolidation date, size, sha256."""
    previous = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    files = {}
    for path in sorted(ARTICLES_DIR.glob("RS-*.xml")):
        m = re.match(r"RS-(?P<sr>.+)-(?P<d>\d{8})-(?P<lang>[A-Z]{2})\.xml$", path.name)
        if not m:
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        old = previous.get("files", {}).get(path.name, {})
        files[path.name] = {
            "sr": m["sr"],
            "language": m["lang"].lower(),
            "consolidation": dt.datetime.strptime(m["d"], "%d%m%Y").date().isoformat(),
            "bytes": len(raw),
            "sha256": digest,
            "downloaded": old.get("downloaded") if old.get("sha256") == digest else dt.date.today().isoformat(),
        }
    manifest = {
        "source": "https://fedlex.data.admin.ch (Akoma Ntoso XML, consolidation in force on the download date)",
        "files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh", action="store_true", help="re-download every law (gets today's consolidations)")
    ap.add_argument("--manifest", action="store_true", help="only rewrite MANIFEST.json from the files on disk")
    ap.add_argument("--sr", nargs="*", help="restrict to these SR numbers")
    args = ap.parse_args(argv)
    if args.manifest:
        write_manifest()
        return 0
    wanted = args.sr or CORPUS_SR
    todo = wanted if args.refresh else [sr for sr in wanted if not present(sr)]
    if not todo:
        print(f"All {len(wanted)} laws are already on disk ({ARTICLES_DIR}). Use --refresh to re-download.")
        return 0
    fetch(todo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
