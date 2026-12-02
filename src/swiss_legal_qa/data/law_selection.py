"""Which laws should the retrieval corpus contain? Data analysis behind ``corpus/laws.py``.

A court decision refers to the laws it cites by *UUID* (``swiss_doc2doc_ir.laws``); the lookup
table ``swiss_legislation`` turns a UUID into a law (SR number, canton, language). We count, for
every **federal** law, how many decisions cite it (the three language editions of a law count
once), rank the laws by that count on the **train** split only, and measure what a corpus of the
top-N laws would cover. Validation and test are only used to check that the choice generalises.

Three coverage measures for a corpus of laws S (all are shares of decisions that cite at least
one law):

* ``usable``       decisions citing at least one law of S. These can enter the fine-tuning set and
                   the benchmark (the filter of notebook 02).
* ``verifiable``   decisions whose cited laws are *all* in S. For these, the hallucination check can
                   verify every citation (nothing is "unverifiable").
* ``citations``    share of all (decision, law) citations that point into S.
"""
from __future__ import annotations

import ast
from collections import Counter

import pandas as pd


def _parse(value) -> list[str]:
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []


def law_directory(legislation) -> tuple[dict[str, str], dict[str, dict]]:
    """``(uuid -> SR number of federal laws, SR -> {abbreviation per language, German title})``.

    Cantonal rows are ignored: some cantons reuse federal SR numbers (Ticino 173.110, Valais 312.0).
    """
    uuid_to_sr: dict[str, str] = {}
    names: dict[str, dict] = {}
    for row in legislation:
        if row["canton"] != "ch":
            continue
        sr = str(row["sr_number"] or "")
        if not sr:
            continue
        uuid_to_sr[row["uuid"]] = sr
        d = names.setdefault(sr, {"title": "", "abbr": {}})
        abbr = str(row["abbreviation"] or "").strip().rstrip(".")
        if row["language"] in ("fr", "de", "it") and abbr:
            d["abbr"].setdefault(row["language"], abbr)
        if row["language"] == "de" and row["title"]:
            d["title"] = str(row["title"])
    return uuid_to_sr, names


def decision_law_sets(laws_column, uuid_to_sr: dict[str, str]) -> list[frozenset[str]]:
    """For every decision, the set of federal laws (SR numbers) it cites."""
    return [frozenset(uuid_to_sr[u] for u in _parse(v) if u in uuid_to_sr) for v in laws_column]


def citation_counts(sets: list[frozenset[str]]) -> Counter:
    """SR number -> number of decisions citing it."""
    return Counter(sr for s in sets for sr in s)


def rank_laws(train_sets: list[frozenset[str]]) -> list[tuple[str, int]]:
    """Laws by decreasing number of train decisions citing them (ties: SR number, for determinism)."""
    return sorted(citation_counts(train_sets).items(), key=lambda kv: (-kv[1], kv[0]))


def coverage(sets: list[frozenset[str]], selected) -> dict[str, float]:
    """The three coverage measures of a corpus ``selected`` (iterable of SR numbers) on ``sets``."""
    sel = frozenset(selected)
    with_laws = [s for s in sets if s]
    n = len(with_laws)
    total_citations = sum(len(s) for s in with_laws)
    return {
        "usable": sum(1 for s in with_laws if s & sel) / n,
        "verifiable": sum(1 for s in with_laws if s <= sel) / n,
        "citations": sum(len(s & sel) for s in with_laws) / total_citations,
    }


def coverage_curve(split_sets: dict[str, list[frozenset[str]]], ranking: list[tuple[str, int]], max_n: int = 60) -> pd.DataFrame:
    """Coverage of the top-N corpus for N = 1..max_n, on every split (ranking comes from train)."""
    order = [sr for sr, _ in ranking]
    rows = []
    for n in range(1, max_n + 1):
        row = {"n_laws": n, "added_sr": order[n - 1]}
        for split, sets in split_sets.items():
            for measure, value in coverage(sets, order[:n]).items():
                row[f"{split}_{measure}"] = value
        rows.append(row)
    df = pd.DataFrame(rows)
    for measure in ("usable", "verifiable", "citations"):
        df[f"gain_{measure}"] = df[f"train_{measure}"].diff().fillna(df[f"train_{measure}"])
    return df


def ranking_table(ranking, split_counts: dict[str, Counter], split_sizes: dict[str, int], names: dict, top: int = 40) -> pd.DataFrame:
    """Readable table of the top laws: counts and shares per split, abbreviations, German title."""
    rows = []
    for rank, (sr, _) in enumerate(ranking[:top], 1):
        d = names.get(sr, {"title": "", "abbr": {}})
        row = {"rank": rank, "sr": sr,
               "abbr_fr/de/it": "/".join(d["abbr"].get(l, "?") for l in ("fr", "de", "it")),
               "title": d["title"][:70]}
        for split, cnt in split_counts.items():
            row[f"{split}_decisions"] = cnt[sr]
            row[f"{split}_share_%"] = round(100 * cnt[sr] / split_sizes[split], 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_selection(curve: pd.DataFrame, n_selected: int, path=None):
    """Two panels: coverage vs number of laws (train and held-out) and the gain of each added law."""
    import matplotlib

    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = {"train": "#1f4e79", "validation": "#6c8ebf", "test": "#d98c2b"}
    for split, color in colors.items():
        a.plot(curve["n_laws"], 100 * curve[f"{split}_verifiable"], color=color, label=f"{split}: every cited law in the corpus")
    a.plot(curve["n_laws"], 100 * curve["train_usable"], color="#1f4e79", ls="--", label="train: at least one cited law in the corpus")
    a.axvline(n_selected, color="#aa3333", lw=1)
    a.annotate(f"{n_selected} laws: {100 * curve.loc[n_selected - 1, 'train_verifiable']:.0f}% fully covered (train)",
               (n_selected, 100 * curve.loc[n_selected - 1, "train_verifiable"]), xytext=(n_selected + 3, 40),
               arrowprops=dict(arrowstyle="->", color="#aa3333"), fontsize=9, color="#aa3333")
    a.set_xlabel("number of laws in the corpus (most cited first)")
    a.set_ylabel("% of decisions")
    a.set_ylim(0, 100)
    a.set_title("What a corpus of the top-N laws covers")
    a.legend(fontsize=8, loc="lower right")
    a.grid(alpha=0.25)

    b.bar(curve["n_laws"], (100 * curve["gain_verifiable"]).clip(lower=1e-3), color="#1f4e79")
    b.axvline(n_selected + 0.5, color="#aa3333", lw=1)
    b.set_xlabel("rank of the law added")
    b.set_ylabel("extra % of decisions fully covered")
    b.set_yscale("log")
    b.set_title("Gain of each additional law (train, log scale)")
    b.grid(alpha=0.25, which="both")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=140)
        plt.close(fig)
    return fig


def articles_per_law(lang: str = "fr") -> pd.DataFrame:
    """Size of each indexed law in the corpus: searchable articles in one language (the index holds
    the three languages, so the vector count is three times the total)."""
    from ..corpus.indexing import is_searchable, parse_law_xml
    from ..corpus.laws import LAW_SPECS
    from ..config import FEDLEX_DIR

    rows = []
    for law in LAW_SPECS:
        path = next(FEDLEX_DIR.glob(f"RS-{law.sr}-*-{lang.upper()}.xml"))
        arts = parse_law_xml(path, lang, law.names[lang], law.abbrevs[lang], law.source)
        rows.append({"sr": law.sr, "code": law.code, "articles": sum(is_searchable(a) for a in arts)})
    return pd.DataFrame(rows)


def stability_table(variants: dict[str, list[frozenset[str]]], chosen, n: int | None = None) -> pd.DataFrame:
    """Would another reasonable ranking have chosen the same laws?

    ``variants`` maps a name (e.g. "train, 2007 or later") to its decision sets. For each, the top-n
    laws (n = len(chosen)) are compared with the chosen ones.
    """
    from ..corpus.laws import BY_SR

    chosen = list(chosen)
    n = n or len(chosen)
    rows = []
    for name, sets in variants.items():
        top = [sr for sr, _ in rank_laws(sets)[:n]]
        rows.append({
            "ranking computed on": name,
            "overlap": f"{len(set(top) & set(chosen))}/{n}",
            "chosen but not in this top": ", ".join(BY_SR[x].code for x in chosen if x not in top) or "-",
            "in this top but not chosen": ", ".join(x for x in top if x not in chosen) or "-",
        })
    return pd.DataFrame(rows)
