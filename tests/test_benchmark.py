from swiss_legal_qa.data.benchmark import (
    build_stratified_benchmark, primary_family, split_dev_test, subsample_per_cell,
)

FILLER = ["mot"] * 60   # enough tokens to pass the minimum-length filters


def row(did, lang, law, art="41"):
    toks = FILLER + ["art", ".", art, law] + FILLER
    return {"decision_id": did, "language": lang, "considerations": toks, "NER_labels": [0] * len(toks)}


FACTS = {f"d{i}": "faits " * 40 for i in range(200)}


def test_primary_family_picks_rarest_indexed_law():
    assert primary_family([("LTF", "1"), ("CO", "41")]) == "private"
    assert primary_family([("BGG", "1"), ("StGB", "111")]) == "criminal"   # German abbreviations are canonicalised
    assert primary_family([("OR", "41"), ("ZPO", "59")]) == "civil_procedure"   # ZPO is rarer than OR
    assert primary_family([("ATSG", "6"), ("IVG", "28"), ("BV", "8")]) == "social_insurance"
    assert primary_family([("KVG", "1")]) is None                      # recognised but not indexed
    assert primary_family([("BV", "8"), ("BGG", "1")]) == "cross_cutting"          # only LTF / Cst: no substantive law
    assert primary_family([("BV", "9"), ("VwVG", "35")]) == "administrative"
    assert primary_family([("StGB", "146"), ("BV", "29")]) == "criminal"          # Cst never decides next to a substantive law


def test_stratified_benchmark_fills_each_bucket_and_reports_short_ones():
    rows = ([row(f"d{i}", "fr", "CO") for i in range(0, 30)]
            + [row(f"d{i}", "fr", "LTF") for i in range(30, 70)]
            + [row(f"d{i}", "fr", "CP") for i in range(70, 73)])           # only 3 criminal cases
    bench, stats = build_stratified_benchmark(rows, FACTS, per_lang_family=10, langs=("fr",), seed=1)
    by = stats["benchmark_by_stratum"]
    assert by["fr/private"] == 10 and by["fr/cross_cutting"] == 10 and by["fr/criminal"] == 3
    short = stats["buckets_shorter_than_requested"]
    assert short["fr/criminal"] == 3 and short["fr/social_insurance"] == 0 and "fr/private" not in short
    assert all("stratum" in x for x in bench)


def test_excluded_ids_never_enter_the_benchmark():
    rows = [row(f"d{i}", "de", "OR") for i in range(20)]
    bench, _ = build_stratified_benchmark(rows, FACTS, per_lang_family=20, langs=("de",), exclude_ids={"d0", "d1"})
    assert {"d0", "d1"}.isdisjoint(x["id"] for x in bench)


def test_dev_test_split_is_stratified_deterministic_and_disjoint():
    rows = [row(f"d{i}", "fr", "CO") for i in range(20)] + [row(f"d{i}", "fr", "LTF") for i in range(20, 40)]
    bench, _ = build_stratified_benchmark(rows, FACTS, per_lang_family=20, langs=("fr",))
    a, b = split_dev_test(bench, 0.5, seed=7), split_dev_test(bench, 0.5, seed=7)
    assert [x["split"] for x in a] == [x["split"] for x in b]
    for stratum in ("private", "cross_cutting"):
        splits = [x["split"] for x in a if x["stratum"] == stratum]
        assert splits.count("dev") == splits.count("test") == 10
    assert len({x["id"] for x in a}) == len(a)


def test_end_to_end_subset_is_nested_balanced_and_keeps_splits():
    rows = [row(f"d{i}", "fr", "CO") for i in range(40)] + [row(f"d{i}", "fr", "LTF") for i in range(40, 52)]
    big = split_dev_test(build_stratified_benchmark(rows, FACTS, per_lang_family=40, langs=("fr",))[0], 0.5, seed=3)
    small = subsample_per_cell(big, per_split=5, seed=3)
    by_split = {(x["stratum"], x["split"]): 0 for x in small}
    for x in small:
        by_split[(x["stratum"], x["split"])] += 1
    assert by_split[("private", "dev")] == by_split[("private", "test")] == 5       # 20 dev + 20 test available
    assert by_split[("cross_cutting", "dev")] == by_split[("cross_cutting", "test")] == 5   # 6 + 6 available
    big_split = {x["id"]: x["split"] for x in big}
    assert all(big_split[x["id"]] == x["split"] for x in small)                    # nested, same assignment
    assert subsample_per_cell(big, 5, seed=3) == small                             # deterministic


def test_small_cells_are_kept_whole():
    rows = [row(f"d{i}", "fr", "CP") for i in range(6)]
    big = split_dev_test(build_stratified_benchmark(rows, FACTS, per_lang_family=40, langs=("fr",))[0], 0.5, seed=1)
    assert len(subsample_per_cell(big, per_split=15, seed=1)) == 6
