---
title: "Traceable Question Answering over SEC 10-K Filings: Structure-Aware Retrieval, Verbatim Citations, and Abstention"
course: CMPT 413/713
type: project
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/traceable-sec-10k-qa.html"
published_date: 2026-12-05
slug: traceable-sec-10k-qa
publish_target: both
date: 2026-11-28
updated: 2026-12-05
tags:
  - cmpt413
  - nlp/retrieval-qa
  - financial-nlp
  - xbrl
---

# Traceable Question Answering over SEC 10-K Filings: Structure-Aware Retrieval, Verbatim Citations, and Abstention

## Problem and Motivation

Form 10-K annual reports filed with the U.S. Securities and Exchange Commission (SEC) are long, heavily structured financial documents that interleave dense narrative prose with multi-column financial tables and cross-section references. For example, Microsoft's FY2025 Form 10-K contains **81 data tables** and **1,551 machine-tagged numbers**, with related disclosures distributed across distant sections—a summary table in Item 7 (Management's Discussion and Analysis) frequently points to detailed schedules many pages later in Item 8 (Financial Statements and Supplementary Data).

In financial analysis, an unsupported or hallucinated figure is worse than returning no answer at all. While generative retrieval-augmented generation (RAG) systems produce fluent responses, verifying whether generated numbers actually follow from their cited sources remains difficult. This project investigates an alternative design: **extractive, attributed question answering with no generative model**. Given a question about a 10-K filing, the system either:

1. returns an answer **copied verbatim** from the filing along with its exact source location (a table cell, an inline-XBRL fact ID, or a sentence), or
2. **abstains** when the filing cannot answer the question (for example, queries about other companies, uncovered or future fiscal periods, market data, or investment advice).

Because every returned answer is copied verbatim rather than generated, faithfulness to the cited span is guaranteed by construction. This isolates two core research questions:

- **Structure-aware vs. fixed-length chunking (RQ1)**: Does chunking by document structure (Items, financial notes, and intact tables) retrieve better evidence than fixed-length character windows when the retriever and extractor are held fixed?
- **Selective abstention (RQ2)**: Can scope rules and confidence thresholding refuse unanswerable questions without falsely refusing answerable ones?

Unlike excerpt-level financial QA benchmarks such as FinQA and TAT-QA—where a short table and nearby prose are already provided—this setting mirrors whole-filing open retrieval (as in FinanceBench), while exploiting the filing's native **inline-XBRL (iXBRL)** tags to assign every reported number a stable, machine-resolvable identifier.

---

## System Architecture and Mathematical Foundations

The system is built around a single-parse iXBRL pipeline, structure-aware chunking, hybrid sparse-dense retrieval with cross-reference following, and a three-route answering and abstention mechanism.

```text
SEC 10-K (inline-XBRL HTML)
        │
        ▼  [Single Parse via lxml + Consistency Checks]
   ┌────┴───────────────────────────────────┐
   ▼                                        ▼
Markdown Text                        SQLite Facts DB
(tables as [[TABLE t_024]]           (fact IDs f0048: concept,
 placeholders + shared IDs)           period, unit, scale, sign)
   │                                        │
   ▼  [Structure-Aware Chunker]             │
274 Chunks (0/81 tables split)              │
   │                                        │
   ▼  [Hybrid Retrieval: BM25 + 200D LSA]   │
Top-5 via RRF + 1-Hop Note Following        │
   │                                        │
   └──────────────┬─────────────────────────┘
                  ▼
         Three-Route QA Engine
   ┌──────────────┼──────────────┐
   ▼              ▼              ▼
Route 1:       Route 2:       Route 3:
XBRL Lookup    Verbatim       Refusal
(coverage≥0.6) Extraction     (scope rules /
               (cell/span, s)  score s < τ)
```

### Single-Parse iXBRL Ingestion

Rather than parsing HTML separately for text retrieval and numerical lookup, the filing's inline-XBRL HTML is parsed once into two synchronized artifacts:

1. **Structured Markdown text**: Narrative sections are preserved in reading order, while each HTML table is replaced by a structured placeholder (for example, `[[TABLE t_024]]`) listing its row labels and column headers.
2. **SQLite facts database**: Every inline-XBRL tagged number receives a persistent identifier (for example, `f0048`) linked to its XBRL concept, reporting period, unit, table position, and normalized numerical value after applying the tag's scale and sign attributes.

Both artifacts share table and fact identifiers so any number referenced in text can be resolved programmatically. Footnote markers, explicit `"Refer to Note n"` cross-references, and XBRL footnote relationships are also indexed during parsing. Statement-level views over the SQLite database (income statement, balance sheet, cash-flow statement, and segment results) expose clean abstractions for direct lookup.

### Structure-Aware Chunking

To prevent tables from being severed from their column headers or footnotes, chunk boundaries follow the filing's hierarchy:

- A new SEC Item or financial note always begins a new chunk.
- A table is never split across chunks or separated from its header and footnotes.
- Every chunk is prefixed with a hierarchical breadcrumb address line constructed from the document tree, e.g.:

```text
[MSFT 10-K FY2025 › ITEM 8 › NOTE 10 — DEBT › Long-term Debt · tables t_051]
```

On Microsoft's FY2025 Form 10-K, this yields **274 chunks** with **0 of 81 tables split**, compared to a fixed-length baseline (1,500-character windows with 200-character overlap) that produces **252 chunks** and splits **23 of 81 tables**.

### Hybrid Retrieval and One-Hop Note Following

Retrieval fuses a lexical (sparse) ranker and a latent semantic (dense) ranker over the chunk collection:

1. **Sparse ranking (BM25)**: For query $q$ and chunk $d$,

$$\mathrm{BM25}(q,d) = \sum_{t \in q} \mathrm{IDF}(t)\,\frac{f_{t,d}\,(k_1 + 1)}{f_{t,d} + k_1 L_d},$$

where $f_{t,d}$ is the frequency of term $t$ in chunk $d$, $L_d = 1 - b + b\,|d|/\overline{|d|}$ normalizes for chunk length relative to the mean chunk length $\overline{|d|}$, and hyperparameters are fixed at $k_1 = 1.2$ and $b = 0.75$.

2. **Dense ranking (200D LSA)**: Chunks and queries are represented in a 200-dimensional Latent Semantic Analysis (LSA) space obtained by truncated singular value decomposition (SVD) of the TF-IDF term-document matrix, scored by cosine similarity (see [[05_word_vectors]] for TF-IDF weighting, cosine similarity, and truncated SVD compression).

3. **Reciprocal Rank Fusion (RRF)**: The sparse and dense rankings are combined without requiring score calibration:

$$\mathrm{RRF}(d) = \sum_{r \in \{\mathrm{BM25},\,\mathrm{LSA}\}} \frac{1}{60 + \mathrm{rank}_r(d)},$$

keeping the top $k = 5$ chunks.

4. **One-hop note following**: Whenever one of the top-5 retrieved chunks contains a cross-reference to a financial note (e.g., `"Refer to Note n"`), the highest-scoring chunk belonging to that referenced note is appended to the candidate set.

### Three-Route Question Answering

Each incoming question is processed through three deterministic routes:

1. **XBRL lookup**: If the question matches a line item in the statement-level views (income statement, balance sheet, cash-flow statement, or segment results) with weighted term coverage $\ge 0.6$, the system returns the normalized tagged value directly along with its fact ID.
2. **Retrieval and verbatim extraction**: Otherwise, rule-based classifiers first predict the expected answer type (`amount`, `percent`, `change`, `count`, or `phrase`).
   - *Table candidates*: Each cell in retrieved tables is scored by IDF-weighted lexical overlap between the question and the cell's row label, agreement between the queried fiscal year and the column header, and agreement with the predicted answer type.
   - *Sentence candidates*: In retrieved prose sentences, the system extracts the first span matching the expected format after the question's keywords.
   - The highest-scoring candidate across table cells and sentences is returned verbatim with its source cell or sentence as the citation, and its score $s$ is recorded as the extraction confidence.
3. **Refusal (abstention)**: Explicit scope rules reject out-of-scope queries (other companies, uncovered or future periods, market data, and investment advice). For in-scope queries, the system refuses whenever $s < \tau$, where the confidence threshold $\tau$ is tuned on the development set.

---

## Implementation Details

The entire pipeline is implemented from scratch in Python without pretrained neural models or external QA frameworks:

- **Parsing and verification (`lxml`, SQLite)**: Custom inline-XBRL parser producing both Markdown and SQLite outputs, accompanied by automated consistency checks verifying round-trip fidelity, income-statement arithmetic identities, XBRL sign conventions, and footnote/cross-reference link resolution.
- **Chunking and retrieval (`scikit-learn`)**: Both structure-aware and fixed-length chunkers, a custom BM25 scorer, `scikit-learn` TF-IDF vectorization and 200-component truncated SVD for LSA, RRF rank merger, and one-hop note expansion.
- **Routing, extraction, and evaluation (`scipy`)**: Statement-view lookup matcher, rule-based answer-type classifier and cell/span extractors, scope- and threshold-based refusal logic, and evaluation scripts using `scipy` for exact McNemar paired significance tests.

---

## Experimental Setup and Results

### Dataset and Evaluation Protocol

Experiments are conducted on **Microsoft's FY2025 Form 10-K** downloaded from SEC EDGAR as inline-XBRL HTML. A 100-question gold set spans four categories:

- **35 XBRL metric questions** targeting tagged financial-statement line items (e.g., *"Net income in fiscal 2024?"*).
- **25 table cell questions** targeting note and MD&A tables (e.g., *"Operating lease cost in FY2025?"*).
- **20 text span questions** answered by narrative sentences (e.g., *"How fast did Azure grow?"*).
- **20 unanswerable questions** outside the filing's scope (e.g., *"Apple's revenue in 2025?"*).

Gold answers were extracted programmatically from the SQLite facts database and filing text so that every answerable question carries an exact gold evidence location. The dataset is split stratified by question type into **30 dev** and **70 test** questions (56 answerable: 25 metric, 17 table cell, 14 text span; and 14 unanswerable). All threshold tuning was performed on the dev split, and the system was frozen prior to test evaluation.

> **Evaluation scope note**: The test-set metrics below were measured at the project milestone prior to completing manual human verification of all 100 gold answers against the raw filing text.

The system is evaluated on seven metrics:

- **Answer accuracy**: Share of answerable questions answered correctly (numeric values evaluated within $0.5\%$ relative tolerance).
- **Citation accuracy**: Share of answerable questions whose cited table cell, fact ID, or sentence matches the gold evidence.
- **Recall@5**: Share of answerable questions whose gold evidence appears in the top-5 retrieved chunks.
- **Refusal precision / recall**: Among refusals, the share that are genuinely unanswerable; among unanswerable questions, the share refused.
- **Coverage & selective accuracy**: Share of all questions answered (not refused), and answer accuracy restricted to the answered subset.

### Controlled $2 \times 2$ Comparison

Four system variants isolate the effects of chunking strategy (RQ1) and the XBRL lookup route while holding retrieval, extraction, and refusal logic identical:

- **S**: Structure-aware chunking (274 chunks, 0/81 tables split) + XBRL lookup.
- **F**: Fixed-length chunking (1,500-char windows, 200-char overlap; 252 chunks, 23/81 tables split) + XBRL lookup.
- **S-ret**: Structure-aware chunking, retrieval only (no XBRL lookup).
- **F-ret**: Fixed-length chunking, retrieval only (no XBRL lookup).

| Metric (%) | **S** | **F** | **S-ret** | **F-ret** |
| :--- | ---: | ---: | ---: | ---: |
| Answer accuracy | **75.0** | 69.6 | 62.5 | 37.5 |
| Citation accuracy | **78.6** | 73.2 | 67.9 | 44.6 |
| Recall@5 | **89.3** | 71.4 | **89.3** | 71.4 |
| Refusal precision | 100.0 | 100.0 | 100.0 | 90.9 |
| Refusal recall | **78.6** | 71.4 | **78.6** | 71.4 |
| Coverage | 84.3 | 85.7 | 84.3 | 84.3 |
| Selective accuracy | **71.2** | 65.0 | 59.3 | 35.6 |

*Test set: 70 questions (56 answerable, 14 unanswerable), evaluated prior to full human verification of the gold set.*

### Key Findings

- **Impact of structure-aware chunking (RQ1)**:
  - Raising Recall@5 from **71.4% to 89.3%** (+17.9 percentage points) confirms that keeping tables intact with their headers and hierarchical address lines substantially improves evidence retrieval.
  - Under retrieval only (**S-ret** vs. **F-ret**), structure-aware chunking improves answer accuracy by **+25.0 percentage points** (**62.5% vs. 37.5%**, exact McNemar $p = 0.001$). Most of this gain comes from metric questions answered via retrieval (**17/25 vs. 6/25** correct), whose figures reside in primary statement tables frequently severed by fixed windows.
  - When the XBRL lookup route is enabled (**S** vs. **F**), lookup answers all **25/25** metric questions in both variants, narrowing the overall accuracy gap to **75.0% vs. 69.6%** (McNemar $p = 0.45$, not statistically significant). However, structure-aware chunking maintains a large advantage on note and MD&A table-cell questions (**64.7% vs. 41.2%**, $n = 17$), whereas fixed-length windows perform slightly better on narrative text-span questions (**50.0% vs. 42.9%**, $n = 14$).
- **Abstention behavior (RQ2)**:
  - System **S** achieved **100.0% refusal precision** (never falsely refusing an answerable question) and **78.6% refusal recall** (refusing 11 of 14 unanswerable questions).
  - Every refusal originated from explicit scope rules: tuning the extraction-score threshold on the dev set yielded $\tau = 0$, showing that a single scalar rule-based confidence score did not separate answerable from unanswerable queries on dev.

---

## Error Analysis, Limitations, and Takeaways

Breaking down the **17 test-set errors** made by the full structure-aware system (**S**) reveals where the pipeline actually fails:

| Error Category | Count | Share of Errors |
| :--- | ---: | ---: |
| Right chunk retrieved, wrong table cell or sentence span selected | 8 | 47.1% |
| Unanswerable question answered instead of refused | 3 | 17.6% |
| Right evidence located, wrong value read | 2 | 11.8% |
| XBRL lookup match ignored a qualifier in the question | 2 | 11.8% |
| Retrieval miss (gold evidence not in top-5) | 2 | 11.8% |
| **Total** | **17** | **100.0%** |

### Engineering Takeaways

1. **Extraction, not retrieval, is the primary bottleneck**: With Recall@5 at 89.3%, only 2 of 17 errors are retrieval misses, while 10 errors (8 wrong cell/span selections + 2 misread values) happen *after* the right chunk or evidence is already retrieved. Notice also that citation accuracy (78.6%) exceeds answer accuracy (75.0%) for **S**, reflecting cases where the system points to the right evidence block yet extracts the wrong number from it.
2. **Structured metadata complements—rather than replaces—document-aware chunking**: Direct XBRL lookup eliminates retrieval errors on standardized financial statements (25/25), but note and MD&A tables lack uniform statement schemas and still depend heavily on structure-preserving chunking (64.7% vs. 41.2%).
3. **Scalar heuristic confidence is insufficient for abstention**: Scope rules cleanly catch obvious out-of-domain queries (other tickers, future years, investment advice) with zero false refusals, but subtle unanswerable questions require a calibrated verifier rather than a raw rule-score cutoff ($\tau = 0$).

### Milestone Scope and Future Extensions

As a non-neural baseline milestone, this system leaves three natural extensions for subsequent iterations:

- **Gold-set verification and broader test coverage**: Completing manual human verification of the 100-question gold set against the source filing and adding dedicated multi-section cross-reference questions (to stress-test one-hop note following) as well as questions targeting XBRL-tagged numbers embedded inside prose note sentences.
- **Neural extraction and dense retrieval**: Replacing the rule-based span/cell extractor with a neural extractive reader (directly addressing the dominant error mode of picking the wrong number in a retrieved sentence) and upgrading 200D LSA to a neural dense retriever.
- **Learned abstention verifier**: Replacing the degenerate $\tau = 0$ confidence threshold with a lightweight learned verifier (following selective-verification approaches such as LAPRAS) trained to decide when a candidate extraction should be abstained.
