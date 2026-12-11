---
title: Contextual Spell Checking with DistilBERT and a Noisy-Channel Candidate Model
course: CMPT 413/713
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/contextual-spell-checking-bert.html"
published_date: 2026-12-05
slug: contextual-spell-checking-bert
publish_target: blog
date: 2026-10-22
updated: 2026-12-05
tags:
  - cmpt413
  - nlp/spell-checking
  - masked-language-models
---

# Contextual Spell Checking with DistilBERT and a Noisy-Channel Candidate Model

## Problem and motivation

Contextual spelling correction takes a whitespace-tokenized sentence together with the zero-based token indices of misspelled words and replaces only those marked tokens while preserving the rest of the sentence and token ordering. For example, given typo positions `0,3` in:

```text
0,3	thier house was father away from my place
```

the target output is:

```text
0,3	their house was farther away from my place
```

Evaluation measures exact case-sensitive token match accuracy over every marked typo position (`ref[loc] == out[loc]`), aggregated across all sentences in the evaluation split.

This problem exposes a symmetry between two naive approaches that fail in opposite ways:

- **Context-only masked language modeling (MLM)** masks the typo token and returns the model's highest-probability fill-in. Because the observed typo characters are ignored, the model selects whatever word is fluent in context rather than what the writer tried to type (for instance, replacing `Sue` with `cathy` in *"Just before Myra left -- Sue was saying good-by to Cathy..."*, where the intended word is `She`).
- **Context-free edit distance** ranks dictionary words by character proximity to the typo alone. It cannot disambiguate real-word errors (`father` vs. `farther`, `Sue` vs. `She`) or typos equidistant from multiple valid words (`thee` is one edit from both `three` and `these`).

Combining a pretrained masked language model (`distilbert-base-uncased`, used strictly for inference without fine-tuning) with an edit-distance error model and a fast dictionary candidate generator resolves both failure modes, raising development-set accuracy from **0.23** (context-only baseline) to **0.828** while keeping inference fast through round-based batching and mask-only vocabulary projection.

---

## Mathematical and architectural foundations

### Noisy-channel formulation

Under the noisy-channel model, a writer intends a word $w$, and a noisy typing channel corrupts $w$ into the observed typo $t$. Given the surrounding sentence context, the most probable intended word is:

$$
\hat{w} = \arg\max_{w} P(w \mid t, \text{context}) = \arg\max_{w} \underbrace{P(w \mid \text{context})}_{\text{language model}} \cdot \underbrace{P(t \mid w)}_{\text{error model}}
$$

Taking logarithms converts the product into an additive objective without changing the maximizer:

$$
\hat{w} = \arg\max_{w} \left[ \log P(w \mid \text{context}) + \log P(t \mid w) \right]
$$

Here $P(w \mid \text{context})$ is estimated by a bidirectional masked language model (compare with autoregressive conditional distributions in [[01b_language_models]]), computed via a log-softmax over the vocabulary logits produced by the neural network's output head (see [[04_neural_networks]]).

Without a corpus of human typing-error statistics, the error model assumes each character edit reduces typo likelihood by a constant factor $e^{\lambda}$:

$$
P(t \mid w) \propto e^{-\lambda \, d(t, w)} \implies \log P(t \mid w) = -\lambda \, d(t, w) + \text{const}
$$

Working in log-probability space puts BERT's probabilities (which span orders of magnitude from $\sim 10^{-1}$ down to $10^{-8}$) on the same additive scale as small integer edit distances. The hyperparameter $\lambda$ acts as an exchange rate between context and spelling:

- With $\lambda = 4$ (used in the initial reranker), a candidate one edit farther from the typo must be $e^4 \approx 55\times$ more probable under BERT to win.
- With $\lambda = 6$ (used in the final candidate model), a 2-edit candidate must be $e^6 \approx 403\times$ more probable in context to beat a 1-edit candidate.

### Multi-WordPiece scoring and length compensation

`distilbert-base-uncased` uses a 30,522-entry WordPiece vocabulary. Many valid words—especially English contractions such as `didn't`, which tokenizes into `["didn", "'", "t"]`—span multiple WordPieces and can never be predicted at a single `[MASK]` position.

For a candidate $c$ that tokenizes into $k$ WordPieces $(c_1, \dots, c_k)$ with $1 \le k \le \text{MAX\_PIECES}$, the typo token is replaced with $k$ consecutive `[MASK]` tokens and the candidate's contextual log-probability is approximated by summing the log-probability of each piece at its corresponding mask position:

$$
\log P_{\text{BERT}}(c \mid \text{context}) \approx \sum_{j=1}^{k} \log P(c_j \text{ at mask } j \mid \text{context})
$$

For example, in *"she `didm't` realize it ."*:

- $k = 1$: `she [MASK] realize it .` scores single-piece candidates (`did`, `dim`, ...).
- $k = 3$: `she [MASK] [MASK] [MASK] realize it .` scores 3-piece candidates such as `didn't` via $\log P(\text{didn}) + \log P(\text{'}) + \log P(\text{t})$.

Simultaneous masking treats the $k$ pieces as conditionally independent given the surrounding context (when predicting the third mask `t`, BERT does not observe that the first mask is `didn`), and summing $k$ negative log-probabilities naturally shifts multi-piece scores downward relative to single-piece candidates. To offset this bias, the final scoring function adds a linear bonus $\beta(k - 1)$:

$$
\operatorname{score}(c) = \log P_{\text{BERT}}(c \mid \text{context}) - \lambda \, d_{\text{DL}}(t, c) + \beta (k - 1), \qquad \lambda = 6,\; \beta = 4
$$

where $d_{\text{DL}}(t, c)$ is the **Damerau–Levenshtein distance**, which counts adjacent character transpositions (e.g., `develpoed` $\to$ `developed`) as a single edit rather than two.

### Fallback scoring

When the dictionary search returns no candidate within `MAX_DIST = 2` (or when every candidate exceeds `MAX_PIECES = 4`), the system falls back to reranking BERT's top $K = 300$ single-mask predictions (excluding `##` WordPiece continuations and `typo.lower()`):

$$
\operatorname{score}_{\text{fb}}(w) = \log P_{\text{BERT}}(w \mid \text{context}) - \lambda_{\text{fb}} \, d_{\text{Lev}}(t, w), \qquad \lambda_{\text{fb}} = 4
$$

where $d_{\text{Lev}}$ is standard Levenshtein edit distance.

---

## System progression and implementation details

The corrector evolved through four distinct stages, each addressing a specific bottleneck of the previous version.

### Stage 1: Context-only baseline (`default.py`)

The baseline wraps `distilbert-base-uncased` in Hugging Face's `pipeline('fill-mask')`, replaces each typo token $i$ with `[MASK]`, requests `top_k=20`, and returns `predict[0]['token_str']`. It discards the `typo` argument completely and outputs lowercase tokens regardless of original capitalization.

### Stage 2: Noisy-channel reranking of MLM top-$K$ (`spellchk_first_draft.py`)

Keeping the `fill-mask` pipeline, the first iteration introduces three changes:

1. **Noisy-channel reranking** with $\log P_{\text{BERT}}(w \mid \text{context}) - 4 \, d_{\text{Lev}}(t, w)$.
2. **Larger candidate pool** (`top_k=20` $\to$ `top_k=300`), raising the fraction of development typos whose gold correction appears in BERT's candidate list from **58%** to **78%**.
3. **Candidate filtering and case restoration**: skips `##` subword fragments and the typo itself, and applies `match_case(typo, word)` to copy all-uppercase (`len(typo) > 1 and typo.isupper()`) or initial-capital (`typo[:1].isupper()`) patterns onto the lowercase DistilBERT prediction.

On the sentence *"Just before Myra left -- **Sue** was saying good-by to Cathy..."*, the noisy-channel score immediately overturns the context-only mistake:

| Candidate | BERT $P(w)$ | $\log P(w)$ | $d_{\text{Lev}}(\text{sue}, w)$ | $\log P - 4d$ |
| :--- | ---: | ---: | ---: | ---: |
| `cathy` | 0.102 | $-2.28$ | 5 | $-22.28$ |
| `myra` | 0.046 | $-3.08$ | 4 | $-19.08$ |
| **`she`** | 0.041 | $-3.19$ | 1 | **$-7.19$** |

However, 22% of gold words still never appear in BERT's top 300 single-mask predictions, and multi-WordPiece words such as contractions remain unreachable with a single `[MASK]`.

### Stage 3: Symmetric-delete candidate generation and multi-WordPiece scoring (`spellchk_before_batching.py`)

Inspired by Peter Norvig's spelling corrector, Stage 3 inverts the search order: instead of asking BERT to guess candidates and reranking them, it generates all known dictionary words within edit distance 2 of the typo and asks BERT to score every candidate using the full 30,522-token log-probability distribution.

- **Dictionary**: all 22,501 alphabetic whole-word entries (`w.isalpha()`) from DistilBERT's 30,522-token vocabulary, unioned with a manual list of 58 common English contractions (`ain't`, `didn't`, `let's`, `'em`, `o'clock`, etc.).
- **Symmetric-delete index**: enumerating Norvig's `edits1`/`edits2` directly for a 10-letter typo generates $54n + 25 = 565$ strings at distance 1 and hundreds of thousands at distance 2. Instead, the system exploits the symmetric-delete property: any two strings within edit distance $d \le 2$ share a common string obtained by deleting at most $d$ characters from each (e.g., `sue` $\to$ `se` and `she` $\to$ `se`). At startup, every dictionary word is indexed under all strings formed by deleting up to 2 characters. At query time, a 10-letter typo generates at most $1 + \binom{10}{1} + \binom{10}{2} = 56$ deletion keys, retrieves candidate words from `delete_index`, and filters them with exact `pylev.damerau_levenshtein(typo, w) <= 2` (excluding `w == typo`).
- **Direct model inference & device selection**: replaces `pipeline('fill-mask')` with `AutoTokenizer` and `AutoModelForMaskedLM` in `.eval()` mode under `torch.no_grad()`, automatically selecting `mps`, `cuda`, or `cpu`.
- **Multi-WordPiece grouping & truncation guard**: candidates are grouped by their WordPiece length $k \in \{1, \dots, 4\}$ (always including $k = 1$ so the fallback distribution is available). After tokenization with `padding=True, truncation=True`, any context where the surviving mask count differs from $k$ (due to truncation on very long sentences) is skipped safely.
- **Soft penalty vs. strict edit-distance priority**: unlike Norvig's strict rule (where any 1-edit word beats every 2-edit word regardless of probability), the soft penalty $\lambda = 6$ lets strong contextual evidence override a single extra edit. On short, heavily corrupted typos this recovers the right word where strict priority fails:

| Typo | Soft penalty (2 edits) | Strict priority (1 edit) |
| :--- | :--- | :--- |
| `ggl` | **`girl`** | `gal` |
| `mstt` | **`most`** | `matt` |
| `ttss` | **`this`** | `tess` |
| `tyer` | **`their`** | `ter` |
| `ttay` | **`today`** | `stay` |

- **Sequential in-sentence conditioning**: `sent[i]` is updated in place before moving to the next typo position in the same sentence, so later typos benefit from earlier corrections.

### Stage 4: Round-based batching and mask-only LM head (`spellchk.py`)

Stage 3 achieves the full accuracy gain, but issuing one model forward pass per typo (only 1–3 short texts per call) underutilizes the accelerator and takes 86.4 s on the development set. Stage 4 refactors `score_candidates` into `build_inputs`, `mask_log_probs`, and `read_scores`, introducing two optimizations that produce bit-for-bit identical corrections (0 of 964 dev sentences differ):

1. **Round-based batching across sentences**: within a single sentence, typo $r+1$ depends on the corrected word at typo $r$, but across different sentences the $r$-th typos are mutually independent. Round $r$ collects `(sent, locations[r])` for every sentence with at least $r+1$ typos (at most 3 rounds on the dataset) and processes them in chunks of `BATCH_SIZE = 32` typo jobs per forward pass. The only trade-off is latency to first output: `spellchk()` buffers all sentences in memory and yields after all rounds complete rather than streaming sentence by sentence.

```python
sentences = list(get_typo_locations(fh))
rounds = max((len(locations) for locations, _ in sentences), default=0)
for r in range(rounds):
    jobs = [(sent, locations[r]) for locations, sent in sentences if r < len(locations)]
    for b in range(0, len(jobs), BATCH_SIZE):
        batch = [
            (sent, i) + build_inputs(sent, i, get_candidates(sent[i]))
            for sent, i in jobs[b:b + BATCH_SIZE]
        ]
        mask_logp = mask_log_probs([text for *_, texts in batch for text in texts])
        for sent, i, by_pieces, piece_counts, texts in batch:
            scored, single_mask_logp = read_scores(by_pieces, piece_counts, mask_logp[:len(texts)])
            mask_logp = mask_logp[len(texts):]
            sent[i] = select_correction(sent[i], scored, single_mask_logp)
```

2. **Mask-only vocabulary projection**: calling `model(**enc).logits` projects every token position in every sequence to 30,522 vocabulary scores—producing a `(num_texts, seq_len, 30522)` tensor and copying it to CPU—even though only the 1–4 `[MASK]` positions per text are ever read. Because DistilBERT's MLM head (`vocab_transform` $\to$ `activation` $\to$ `vocab_layer_norm` $\to$ `vocab_projector`) acts independently on each token position, slicing `hidden[is_mask]` before applying the head yields identical log-probabilities while shrinking both projection compute and device-to-host transfer to `(total_masks, 30522)`:

```python
def mask_log_probs(texts):
    enc = tokenizer(texts, return_tensors='pt', padding=True, truncation=True).to(device)
    with torch.no_grad():
        hidden = model.distilbert(
            input_ids=enc['input_ids'],
            attention_mask=enc['attention_mask'],
        )[0]
        is_mask = enc['input_ids'] == tokenizer.mask_token_id
        h = model.vocab_projector(
            model.vocab_layer_norm(model.activation(model.vocab_transform(hidden[is_mask])))
        )
        logp = h.log_softmax(-1).cpu()
    counts = is_mask.sum(1).tolist()
    return list(torch.split(logp, counts))
```

### Hyperparameter summary

| Parameter | Value | Role |
| :--- | ---: | :--- |
| `MAX_DIST` | 2 | Maximum Damerau–Levenshtein distance for dictionary candidates |
| `DIST_WEIGHT` ($\lambda$) | 6 | Edit-distance penalty per edit in candidate scoring |
| `PIECE_BONUS` ($\beta$) | 4 | Log-probability bonus per additional WordPiece ($k - 1$) |
| `MAX_PIECES` | 4 | Maximum WordPiece length scored for a candidate |
| `FALLBACK_TOP_K` | 300 | Single-mask BERT candidates reranked when dictionary search is empty |
| `FALLBACK_WEIGHT` ($\lambda_{\text{fb}}$) | 4 | Levenshtein penalty used in fallback reranking |
| `BATCH_SIZE` | 32 | Number of typo jobs grouped per forward pass |

---

## Experimental results and ablations

All quantitative metrics below were measured on the development set (964 sentences, 1,724 typo positions) and a 24-sentence diagnostic subset (39 typo positions). Test-set references are withheld, so no test accuracy is locally measurable.

### Progression across stages

| Stage | 24-sent subset (39 typos) | Full dev set (1,724 typos) | Key change |
| :--- | :---: | :---: | :--- |
| `default.py` (baseline) | 0.179 (7/39, 0.2 s) | 0.23 | Context-only top-1 MLM prediction |
| `spellchk_first_draft.py` | 0.846 (33/39, 0.4 s) | 0.752\* | Top-300 reranking with $\log P - 4d_{\text{Lev}}$ + `match_case` |
| `spellchk_before_batching.py` | 0.923 (36/39, 0.2 s) | 0.828 | Symmetric-delete candidates + multi-WordPiece scoring |
| `spellchk.py` (final) | 0.923 (36/39) | **0.828** | Round-based batching + mask-only MLM head (exact output match) |

*\*0.752 is the recorded stdout of the executed full-dev ablation cell (and narrative text) in the experiment notebook; the notebook's earlier markdown summary table lists 0.750.*

### Component ablation study (full development set)

| Configuration | Dev accuracy | $\Delta$ vs. final |
| :--- | :---: | :---: |
| **Final (`spellchk.py`)** | **0.828** | — |
| Final without piece bonus ($\beta = 0$) | 0.827 | $-0.001$ |
| Final without multi-mask scoring (`MAX_PIECES = 1`) | 0.825 | $-0.003$ |
| Final without contraction list | 0.825 | $-0.003$ |
| Final with strict edit-distance priority (`DIST_WEIGHT = 1000`) | 0.799 | $-0.029$ |
| First draft (BERT top-300, $\log P - 4d_{\text{Lev}}$) | 0.752 | $-0.076$ |

Two findings stand out from the ablation:

1. **Candidate recall and soft error weighting drive nearly the entire gain**: switching from BERT top-300 generation to symmetric-delete dictionary search adds **+7.6 percentage points**, and replacing Norvig's strict edit-distance priority with a soft penalty ($\lambda = 6$) accounts for **+2.9 percentage points**.
2. **Multi-WordPiece scoring and contractions add +0.3 percentage points** (`0.825` $\to$ `0.828`): contractions are rare in the development set, so the aggregate delta is small, yet multi-mask scoring fixes cases such as `didm't` $\to$ `didn't` that are structurally impossible with a single mask.

### Batching and inference efficiency

| Version | Dev runtime | Dev + test full run | Dev accuracy | Output diff (dev) |
| :--- | ---: | ---: | :---: | :---: |
| `spellchk_before_batching.py` | 86.4 s | ~3 min | 0.828 | — |
| `spellchk.py` (final) | **13.4 s** | **~40 s** | 0.828 | 0 / 964 sentences |

Round-based batching combined with mask-only projection achieves a **6.4$\times$ speedup** on the development set (and roughly **4.5$\times$** on dev + test) with zero change in predictions. In a separate notebook ablation run (on faster accelerator hardware), full-dev evaluation took 20 s for `spellchk_first_draft.py`, 10 s for `spellchk_before_batching.py`, and 5 s for `spellchk.py`.

---

## Takeaways and failure modes

Inspecting the remaining errors on the 24-sentence diagnostic subset (`Rjel` $\to$ `Reel` instead of `Rachel`; `uhclaspig` $\to$ `clapping` instead of `unclasping`; `simple-seeing` $\to$ `simple` instead of `simple-seeming`) highlights four concrete limitations of the current design:

1. **Closed alphabetic vocabulary**: filtering DistilBERT's vocabulary with `w.isalpha()` excludes hyphenated compounds (`simple-seeming`) and rare or inflected words that DistilBERT only represents as subword sequences (`unclasping`), as well as out-of-vocabulary proper nouns (`Rachel` when the typo `Rjel` is at edit distance 3 or misses the candidate set). Expanding the dictionary with an external lexicon or hyphen-aware splitting would directly address these misses.
2. **Simultaneous-mask independence**: scoring multi-WordPiece candidates with $k$ simultaneous `[MASK]` tokens ignores inter-piece dependencies and requires a heuristic $\beta(k - 1)$ bonus. Iterative left-to-right unmasking or pseudo-log-likelihood scoring would be more accurate at the cost of extra forward passes.
3. **Truncation edge case in fallback**: if a very long sentence truncates away even the single-mask position, `single_mask_logp` remains `None`; if `scored` is simultaneously empty, `single_mask_logp.topk(...)` would raise an error unless guarded with a passthrough fallback.
4. **Simple case restoration**: `match_case()` restores all-uppercase and title-case words, but cannot reconstruct internal mixed-case patterns (e.g., `McDonald` or `iPhone`).

**Transferable engineering lessons:**

- **Invert generation when recall is bounded**: asking a language model to generate top-$K$ candidates caps recall at 78%, whereas generating candidates cheaply via a symmetric-delete index and scoring them against the full MLM output distribution raises accuracy by over 7.5 points without fine-tuning.
- **Batch across independent instances to preserve sequential dependencies**: round-based batching respects within-sentence left-to-right conditioning while recovering GPU/MPS utilization across sentences.
- **Slice before the vocabulary projection**: in masked language models, the final linear projection to $|V| = 30{,}522$ dominates output memory and device-to-host transfers; applying the LM head exclusively to `[MASK]` hidden states gives an exact, drop-in speedup.
