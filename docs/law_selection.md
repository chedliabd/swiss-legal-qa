# Which laws are in the corpus, and why these 20

Every number below is produced by `scripts/select_laws.py` (the same analysis, step by step, is
`notebooks/00_law_selection.ipynb`). The law list itself is `src/swiss_legal_qa/corpus/laws.py`; a test and the
notebook check that it still equals the ranking computed here.

## Question

The system answers questions from Federal Supreme Court case facts and is judged on the articles it cites.
A citation can only be **verified** (real article or hallucination) if its law is in the corpus, and a gold
citation can only be **retrieved** if its law is in the index. So: which laws should the corpus contain?

## Method

1. Take the catalogue of federal laws (`rcds/swiss_legislation`, `canton == 'ch'`; 15,840 UUIDs for 5,183 laws).
   A law has one UUID per language edition, so a law is counted once per decision.
2. For every decision of `rcds/swiss_doc2doc_ir` (141,341 decisions), collect the set of federal laws it cites.
3. **Rank the laws by the number of train decisions citing them.** The splits are chronological
   (train 1996-2015, validation 2016-2017, test 2018-2022), so validation and test are an honest check.
4. Keep the top 20, if each is available as current Akoma Ntoso XML in FR, DE and IT on Fedlex
   (all 20 are, `data/raw/fedlex/MANIFEST.json`).

## Result 1: the ranking

Decisions citing the law, in % of all decisions of the split (top 25 shown; the first 20 are the corpus).

| # | SR | Law (FR / DE / IT) | train | validation | test |
|---|---|---|---|---|---|
| 1 | 173.110 | LTF / BGG / LTF, Federal Supreme Court Act | 56.4 | 86.0 | 85.7 |
| 2 | 101 | Cst / BV / Cost, Constitution | 17.2 | 17.4 | 18.7 |
| 3 | 210 | CC / ZGB / CC, Civil Code | 10.1 | 9.9 | 9.4 |
| 4 | 311.0 | CP / StGB / CP, Criminal Code | 9.0 | 10.7 | 11.9 |
| 5 | 220 | CO / OR / CO, Code of Obligations | 8.8 | 8.5 | 8.4 |
| 6 | 830.1 | LPGA / ATSG / LPGA, social insurance, general part | 8.7 | 8.4 | 8.2 |
| 7 | 831.20 | LAI / IVG / LAI, disability insurance | 7.2 | 3.7 | 3.7 |
| 8 | 312.0 | CPP / StPO / CPP, Criminal Procedure Code | 5.2 | 13.3 | 14.7 |
| 9 | 272 | CPC / ZPO / CPC, Civil Procedure Code | 5.0 | 9.4 | 9.1 |
| 10 | 281.1 | LP / SchKG / LEF, debt enforcement and bankruptcy | 4.3 | 3.6 | 3.9 |
| 11 | 832.20 | LAA / UVG / LAINF, accident insurance | 3.4 | 1.6 | 2.0 |
| 12 | 172.021 | PA / VwVG / PA, administrative procedure | 3.2 | 1.6 | 1.6 |
| 13 | 831.201 | RAI / IVV / OAI, disability insurance ordinance | 3.1 | 1.8 | 1.9 |
| 14 | 273 | PCF / BZP / PC, federal civil procedure | 2.7 | 3.8 | 3.4 |
| 15 | 831.10 | LAVS / AHVG / LAVS, old-age insurance | 2.6 | 1.0 | 1.0 |
| 16 | 837.0 | LACI / AVIG / LADI, unemployment insurance | 2.4 | 0.8 | 1.0 |
| 17 | 832.202 | OLAA / UVV / OAINF, accident insurance ordinance | 1.7 | 0.8 | 0.8 |
| 18 | 741.01 | LCR / SVG / LCStr, road traffic | 1.6 | 1.8 | 1.5 |
| 19 | 831.101 | RAVS / AHVV / OAVS, old-age insurance ordinance | 1.4 | 0.6 | 0.5 |
| 20 | 642.11 | LIFD / DBG / LIFD, direct federal tax | 1.4 | 1.8 | 1.8 |
| 21 | 832.10 | LAMal / KVG / LAMal, health insurance | 1.3 | 0.7 | 0.6 |
| 22 | 291 | LDIP / IPRG / LDIP, private international law | 1.2 | 1.1 | 0.9 |
| 23 | 837.02 | OACI / AVIV / OADI, unemployment ordinance | 1.1 | 0.3 | 0.5 |
| 24 | 351.1 | EIMP / IRSG / AIMP, mutual legal assistance | 1.0 | 0.5 | 0.5 |
| 25 | 312.5 | LAVI / OHG / LAV, victim assistance | 0.8 | 0.1 | 0.1 |

The first version of the project indexed four laws (CO, LTF, CP, CPP). The Constitution (#2), the Civil Code (#3)
and the social-insurance laws (#6, #7) were not among them. The Code of Obligations is only #5.

LTF is 56% in train but 86% in validation and test. The reason is time: the Court Act exists since 2007, and the
34% of train decisions dated 2006 or earlier cite its predecessor (0% cite LTF). Since 2007 the share is 85-86% in
every split.

## Result 2: what a top-N corpus covers

![coverage](img/law_selection.png)

Shares of the decisions that cite at least one federal law. *usable*: cites at least one corpus law (it can enter the
fine-tuning set and the benchmark). *verifiable*: **every** cited law is in the corpus (nothing is "unverifiable").
*citations*: share of all (decision, law) citations that fall into the corpus.

| Corpus | usable (train) | verifiable (train / val / test) | citations (train) |
|---|---|---|---|
| first version, 4 laws | 78.4% | 32.8% / 44.8% / 43.7% | 45.7% |
| top 10 | 92.5% | 64.3% / 74.7% / 72.2% | 75.9% |
| **top 20 (chosen)** | **97.9%** | **82.3% / 86.9% / 84.4%** | **89.5%** |
| top 30 | 99.3% | 89.5% / 90.8% / 88.3% | 94.0% |
| top 50 | 99.7% | 94.5% / 94.7% / 91.9% | 96.9% |

With 20 laws the hallucination check can verify every citation of 82-87% of the decisions, against 33-45% with four.
The choice generalises: the held-out splits, which the ranking never saw, are covered at least as well as train.

## Why 20 and not 10 or 50

* **There is no sharp elbow.** Each added law is worth about 1 point of decisions fully covered from rank 15 to 25
  (rank 15: 1.28, rank 20: 1.28, rank 21: 0.84, rank 23: 1.36; the largest gain after rank 20 is 1.36), then 0.48 at
  rank 30, 0.19 at rank 40 and 0.17 at rank 50. Twenty is a budget decision, not a mathematical optimum.
* **Cost grows linearly, benefit does not.** The 20 laws are 6,500 searchable articles per language, **19,500 vectors**
  (the first version had 7,737). That is about 2.5 times the embedding time and index size (measured on a sample of
  160 articles: 117 ms per article on the M1 Mac, so about 40 minutes for the full build; the longest article, 3,058
  tokens, embeds without problem), still small enough for an exact flat index. Going to 50 laws
  would add 12 points on train (94.5% vs 82.3%) and 7.5 on test (91.9% vs 84.4%). The size of laws 21-50 has not been
  measured (their XML is not downloaded).
* **Ten would leave a quarter to a third of the decisions not fully covered** (64% on train, 72-75% on validation and
  test). It would also leave out six of the eight social-insurance laws (LAA, RAI, LAVS, LACI, OLAA, RAVS).

## Result 3: the choice is stable

Would another reasonable ranking have chosen the same laws?

| Ranking computed on | Overlap with the 20 chosen | Chosen but not in that top 20 | In that top 20 but not chosen |
|---|---|---|---|
| train, all years (used) | 20 / 20 | none | none |
| train, 2007 or later | 19 / 20 | RAVS | SR 291 (private international law) |
| validation (2016-17) | 19 / 20 | RAVS | SR 291 |
| test (2018-22) | 18 / 20 | OLAA, RAVS | SR 142.20 (Foreign Nationals Act), SR 291 |
| train + validation + test pooled | 20 / 20 | none | none |

The core (ranks 1-17) never changes. Only the boundary (ranks 18-23) moves, because those laws are cited by about
1% of decisions each.

## Cost per law

| Law | articles (FR) | cumulative vectors | train decisions fully covered |
|---|---|---|---|
| LTF | 138 | 414 | 24.2% |
| Cst | 231 | 1,107 | 30.1% |
| CC | 1,068 | 4,311 | 34.2% |
| CP | 436 | 5,619 | 38.7% |
| CO | 1,527 | 10,200 | 43.6% |
| LPGA | 93 | 10,479 | 46.0% |
| LAI | 134 | 10,881 | 50.8% |
| CPP | 478 | 12,315 | 55.9% |
| CPC | 427 | 13,596 | 60.3% |
| LP | 395 | 14,781 | 64.3% |
| LAA | 125 | 15,156 | 66.4% |
| PA | 88 | 15,420 | 67.8% |
| RAI | 180 | 15,960 | 70.9% |
| PCF | 87 | 16,221 | 73.5% |
| LAVS | 136 | 16,629 | 74.8% |
| LACI | 147 | 17,070 | 76.2% |
| OLAA | 157 | 17,541 | 78.1% |
| LCR | 160 | 18,021 | 79.6% |
| RAVS | 267 | 18,822 | 81.0% |
| LIFD | 226 | 19,500 | 82.3% |

Two of the 20 laws, CC (1,068 articles) and CO (1,527), hold 40% of the articles. Many small social-insurance laws are
cheap and useful (LPGA: 93 articles, +2.4 points of decisions fully covered).

## What this choice does not solve

* **Three of the 20 are ordinances** (RAI, OLAA, RAVS). They are cited a lot by social-insurance cases, but an
  ordinance's articles are less stable than a law's.
* **Law versions.** The Fedlex files are the consolidations in force on 29 Nov 2026 (the Constitution: 2024, the Civil
  Code: July 2026). The rulings are from 1996-2022. An article can have been renumbered or repealed in between.
  Repealed articles still count as existing numbers, so they are never flagged as hallucinations.
* **17.7% of the train decisions that cite a federal law** also cite at least one law outside the corpus (validation
  13.1%, test 15.6%). Citations to those laws are reported as `n_unverifiable`, never as hallucinations.
* **Law families are unevenly represented.** Social insurance has 8 of the 20 laws. The benchmark is therefore
  stratified by law family (7 families, `corpus.laws.FAMILIES`), not by law. A case gets the family of the rarest
  *substantive* law it cites; LTF and the Constitution are cross-cutting (cited in every area), so they decide only
  when nothing else is cited. These `cross_cutting` cases (the court cites only procedure and constitutional guarantees)
  are the ones where retrieval from the case facts is hardest: in a first version of the benchmark that put them in two
  strata (63 of 252 cases), dense retrieval found a cited article in the top 10 for 1 of them (1.6%), against 32.3% for
  the other 189 cases.

## Reproduce

```bash
python scripts/select_laws.py          # prints the tables, writes artifacts/law_selection/*.csv and the figure
python -m swiss_legal_qa.corpus.fedlex # downloads the XML of any law missing from data/raw/fedlex (none by default)
```
