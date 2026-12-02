"""Consistency of the law registry (corpus/laws.py) and of the committed Fedlex files."""
import hashlib
import json

import pytest

from swiss_legal_qa.config import FEDLEX_DIR
from swiss_legal_qa.corpus import laws
from swiss_legal_qa.corpus.fedlex import MANIFEST_PATH


def test_twenty_laws_with_unique_sr_codes_and_valid_families():
    assert len(laws.LAW_SPECS) == 20
    assert len({l.sr for l in laws.LAW_SPECS}) == len({l.code for l in laws.LAW_SPECS}) == 20
    assert all(l.family in laws.FAMILIES for l in laws.LAW_SPECS)
    assert set(l.family for l in laws.LAW_SPECS) == set(laws.FAMILIES)       # every family is used


def test_registry_is_ordered_by_decreasing_citation_count():
    counts = [l.train_decisions for l in laws.LAW_SPECS]
    assert counts == sorted(counts, reverse=True)


def test_language_variants_map_to_one_code():
    for ab, code in [("OR", "CO"), ("BGG", "LTF"), ("StGB", "CP"), ("StPO", "CPP"), ("ZGB", "CC"), ("BV", "Cst"),
                     ("Cost", "Cst"), ("ATSG", "LPGA"), ("IVG", "LAI"), ("SchKG", "LP"), ("LEF", "LP"),
                     ("ZPO", "CPC"), ("UVG", "LAA"), ("LAINF", "LAA"), ("VwVG", "PA"), ("IVV", "RAI"), ("OAI", "RAI"),
                     ("DBG", "LIFD"), ("SVG", "LCR"), ("LCStr", "LCR"), ("AHVV", "RAVS")]:
        assert laws.canon_law(ab) == code, ab
    assert laws.canon_law("KVG") == "LAMal" and "LAMal" not in laws.INDEXED_CODES   # known, not indexed
    assert laws.canon_law("unknown") == "unknown"


def test_every_law_has_its_xml_in_every_language():
    for l in laws.LAW_SPECS:
        for lang in laws.LANGS:
            assert len(list(FEDLEX_DIR.glob(f"RS-{l.sr}-*-{lang.upper()}.xml"))) == 1, (l.sr, lang)


def test_manifest_matches_the_files_on_disk():
    manifest = json.loads(MANIFEST_PATH.read_text())["files"]
    on_disk = {p.name for p in FEDLEX_DIR.glob("RS-*.xml")}
    assert set(manifest) == on_disk and len(on_disk) == 60
    for name, info in manifest.items():
        assert hashlib.sha256((FEDLEX_DIR / name).read_bytes()).hexdigest() == info["sha256"], name
