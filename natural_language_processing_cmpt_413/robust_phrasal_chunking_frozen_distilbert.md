---
title: Robust Phrasal Chunking with Frozen and Fine-Tuned DistilBERT, CRFs, Typo Augmentation, and Ensembling
course: CMPT 413/713
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/robust-phrasal-chunking-frozen-distilbert.html"
published_date: 2026-12-05
slug: robust-phrasal-chunking-frozen-distilbert
publish_target: blog
date: 2026-10-27
updated: 2026-12-05
tags:
  - cmpt413
  - nlp/sequence-labeling
  - crf
  - distilbert
---

# Robust Phrasal Chunking with Frozen and Fine-Tuned DistilBERT, CRFs, Typo Augmentation, and Ensembling

## Problem and Motivation

Phrasal chunking (shallow parsing) segments a sentence into non-overlapping syntactic constituents—such as noun phrases (`NP`), verb phrases (`VP`), and prepositional phrases (`PP`)—using BIO sequence tags (`B-X` for the beginning of a phrase of type `X`, `I-X` for its continuation, and `O` outside any chunk). On clean CoNLL-2000 text (8,936 training sentences, 22 BIO tags), pretrained Transformer encoders achieve strong accuracy. When evaluation text contains character-level misspellings, however, uncased WordPiece tokenization shatters corrupted words into rare subword fragments that a clean-trained tagger has rarely seen, collapsing chunk boundaries and degrading span-level $F_1$ (`FB1`).

Measuring the out-of-vocabulary rate for words of 4 or more characters against 90% of the training corpus quantifies the domain shift across splits:

| Split / Input | Unknown Words (4+ chars) |
| :--- | :---: |
| Held-out clean training sentences (10%) | 8.3% |
| Noisy development set (`dev.txt`, 23,663 tokens, 11,896 gold phrases) | 25.4% |
| Noisy test set (`test.txt`, 23,714 tokens) | 46.5% |
| Test-like synthetic dev (`dev_noisier.txt`, extra `add_typos(..., 0.3)`) | 45.6% |

Roughly one in six longer words in dev—and roughly four in ten in test—is corrupted by internal character edits matching the perturbations studied by Pruthi et al. (2019): dropped letters (*Internatinal*), inserted letters (*Grmoup*), substituted letters (*Rqckwell*), adjacent swaps (*maojr*, *siad*), and scrambled interiors (*ficaannil*).

This note documents a systematic study of robust phrasal chunking on `distilbert-base-uncased` across two encoder regimes:

1. **Frozen-encoder regime** (`default.py`, `bertchunker_frozen.py`, `bertchunker_exp.py`): All DistilBERT weights remain strictly frozen (`requires_grad_(False)` and `encoder.eval()`), isolating how much task-specific heads (MLPs), structured decoding (linear-chain CRF), POS context features, and synthetic noise can recover from fixed representations (improving dev FB1 from **61.45** to **94.70–94.81**).
2. **Fine-tuned encoder regime** (`bertchunker.py`, `answer/experiments/*.py`): DistilBERT is fine-tuned jointly with the task head, enabling a controlled factorial comparison of linear vs. MLP heads, softmax vs. CRF decoding, typo augmentation sweeps ($p \in [0.0, 0.9]$), layer mixing, character BiLSTM features, dictionary-based spelling correction, and emission-cached ensembling (improving dev FB1 from **90.67** to **96.44**, and **96.00** on test-like noisy dev).

---

## Mathematical and Architectural Foundations

### Subword-to-Word Alignment and Tagging Baselines

Given a tokenized sentence of $m$ words, the uncased WordPiece tokenizer produces a sequence of $n \ge m$ subwords $x = (x_1, \dots, x_n)$ along with a subword-to-word mapping `word_ids`. In the baseline pipeline (`default.py` and `bertchunker.py`), every subword inherits its parent word's gold tag during training, and at inference time each word receives the predicted tag of its **first** subword.

A standard token-level classifier (extending multiclass [[03_logistic_regression]] to contextual Transformer states) projects each subword representation $h_i \in \mathbb{R}^{d}$ ($d = 768$ for `distilbert-base-uncased`) to emission logits $E_i \in \mathbb{R}^{T}$ ($T = 22$ tags) and minimizes independent per-subword negative log-likelihood over non-padding positions:

$$
\mathcal{L}_{\text{softmax}}(x, y) = -\frac{1}{n} \sum_{i=1}^{n} \log \frac{\exp(E_{i, y_i})}{\sum_{t=1}^{T} \exp(E_{i, t})}
$$

Because each position is decoded independently via $\hat{y}_i = \arg\max_t E_{i, t}$, per-subword softmax ignores structural BIO dependencies and frequently emits illegal tag transitions (such as `O` $\to$ `I-NP` or `B-NP` $\to$ `I-VP`).

### Linear-Chain Conditional Random Field (CRF)

A linear-chain CRF models the joint conditional probability of an entire tag sequence $y = (y_1, \dots, y_n) \in \{1, \dots, T\}^n$ given the emission matrix $E \in \mathbb{R}^{n \times T}$ and learnable transition parameters $A \in \mathbb{R}^{T \times T}$, start scores $A_{\text{START}} \in \mathbb{R}^{T}$, and end scores $A_{\text{END}} \in \mathbb{R}^{T}$. The sequence score is

$$
s(x, y) = A_{\text{START}, y_1} + \sum_{i=1}^{n} E_{i, y_i} + \sum_{i=2}^{n} A_{y_{i-1}, y_i} + A_{y_n, \text{END}}
$$

Normalizing over the set $\mathcal{Y}(x)$ of all $T^n$ valid-length tag sequences yields the log-likelihood

$$
\log p(y \mid x) = s(x, y) - \log Z(x), \qquad \log Z(x) = \log \sum_{y' \in \mathcal{Y}(x)} \exp s(x, y')
$$

Training minimizes $-\log p(y_{\text{gold}} \mid x)$ averaged over the batch. Rather than enumerating $T^n$ paths, the forward algorithm computes $\log Z(x)$ in $O(n T^2)$ time via the recurrence

$$
\alpha_1(j) = A_{\text{START}, j} + E_{1, j}
$$

$$
\alpha_t(j) = \operatorname{logsumexp}_{i=1}^{T} \left( \alpha_{t-1}(i) + A_{i, j} + E_{t, j} \right), \qquad t = 2, \dots, n
$$

$$
\log Z(x) = \operatorname{logsumexp}_{j=1}^{T} \left( \alpha_n(j) + A_{j, \text{END}} \right)
$$

At inference time, exact maximum a posteriori decoding $\hat{y} = \arg\max_{y \in \mathcal{Y}(x)} s(x, y)$ replaces $\operatorname{logsumexp}$ with $\max$ and backtracks via the Viterbi algorithm. To enforce hard BIO grammar during Viterbi decoding, `bio_constraints` adds a penalty of $-10000$ to `start[j]` for every `I-X` tag and to `trans[i, j]` whenever tag $j$ is `I-X` and tag $i$ is neither `B-X` nor `I-X`.

### Classification Heads, Layer Mixing, and Character BiLSTM

Three architectural extensions were evaluated on top of DistilBERT (building on feedforward and sequence representations from [[04_neural_networks]]):

- **MLP heads**:
  - In the **frozen-encoder** experiments (`bertchunker_frozen.py`, `bertchunker_exp.py`), compact 1- and 2-hidden-layer GELU MLPs (`768 -> 256 -> 22` and `768 -> 256 -> 256 -> 22`, with dropout $0.0$ or $0.2$) were tested, optionally concatenated with 32-d POS tag embeddings across a $\pm 2$ word window ($768 + 5 \times 32 = 928$ input dimensions).
  - In the **fine-tuned** experiments (`bertchunker.py`), `--head mlp` uses a bottleneck-expansion feed-forward head:
    `Dropout(0.1) -> Linear(d_in, 3072) -> GELU -> Linear(3072, 768) -> GELU -> Dropout(0.1) -> Linear(768, 22)`.
- **Learned layer mixing (`--mix-layers`)**: Computes a softmax-weighted combination of all 7 DistilBERT hidden states $H^{(0)}, \dots, H^{(6)}$ (embedding layer plus 6 Transformer blocks) with learned scalar logits $w \in \mathbb{R}^7$:

$$
h_i = \sum_{\ell=0}^{6} \frac{\exp(w_\ell)}{\sum_{k=0}^{6} \exp(w_k)} H_i^{(\ell)}
$$

- **Character BiLSTM (`--char-lstm`)**: Encodes each word's raw ASCII characters (preserving original casing discarded by the uncased tokenizer, truncated to 30 characters) using a 50-d character embedding and a 1-layer bidirectional LSTM with 50 hidden units per direction (`output_dim = 100`). Each word's 100-d vector is broadcast to all of its subwords via `gather` and concatenated to the 768-d encoder output ($d_{\text{in}} = 868$).

### Score-Level CRF Ensembling

Rather than taking a post-hoc per-token majority vote over decoded tag strings (which can break BIO coherence), `EnsembleModel` combines $M$ trained CRF models in score space before running a single Viterbi pass:

$$
\bar{E}_{t, j} = \frac{1}{M} \sum_{m=1}^{M} E^{(m)}_{t, j}, \qquad \bar{A} = \frac{1}{M} \sum_{m=1}^{M} A^{(m)}
$$

(with $\bar{A}_{\text{START}}$ and $\bar{A}_{\text{END}}$ averaged identically). Decoding $(\bar{E}, \bar{A}, \bar{A}_{\text{START}}, \bar{A}_{\text{END}})$ with Viterbi and BIO constraints guarantees a globally optimal sequence under the averaged CRF.

---

## Implementation Details

### Frozen-Encoder Enforcement and Word-Level POS Branch

In `default.py`, `bertchunker_frozen.py`, and `bertchunker_exp.py`, freezing DistilBERT requires two safeguards:

1. Setting `self.encoder.requires_grad_(False)` and excluding encoder parameters from the optimizer.
2. Overriding `TransformerModel.train(self, mode=True)` to call `self.encoder.eval()` so DistilBERT's internal dropout remains disabled even while the task head trains.

Checkpoints record `'encoder_training_policy': 'frozen-base-v1'` and reject legacy checkpoints lacking this metadata. In `bertchunker_exp.py`, rather than running the CRF over duplicated subword tags, the model gathers each word's **first-subword** hidden state (`encoded.gather(1, positions)`), concatenates a $\pm 2$ window of learned 32-d POS embeddings (padded with `<PAD>` at sentence boundaries), passes the 928-d vector through the 2-layer 256-unit GELU MLP (dropout 0.2), and applies a word-level `LinearChainCRF` trained for 20 epochs (`lr = 1e-3`, batch size 16) with per-word synthetic noise (`NOISE_PROBABILITY = 0.2`: internal swap, delete, or replace).

### Fine-Tuned Pipeline, Masking, and Optimization (`bertchunker.py`)

In `bertchunker.py`, batches of 16 sentences are shuffled each epoch and padded to `max_len`. A boolean mask `mask = (arange(max_len) < lengths)` ensures padded positions contribute zero loss in both softmax NLL (`F.nll_loss(log_probs[mask], targets[mask])`) and CRF training:

```python
def _log_partition(self, emissions, mask):
    alpha = self.start_transitions + emissions[:, 0]               # (B, T)
    for t in range(1, emissions.size(1)):
        next_alpha = torch.logsumexp(
            alpha.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1), dim=1)
        alpha = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha)
    return torch.logsumexp(alpha + self.end_transitions, dim=1)    # (B,)
```

Separate Adam optimizers match the scale of each component:

- Encoder + classification head: $\text{lr} = 5 \times 10^{-5}$ (with optional `--lr-decay`: linear warmup over the first 10% of steps, then linear decay to 0).
- CRF parameters ($22 \times 22 + 2 \times 22 = 528$ scalars, zero-initialized) and optional `layer_weights`: $\text{lr} = 10^{-2}$.
- Optional `CharEncoder` BiLSTM: $\text{lr} = 10^{-3}$.

### Synthetic Typo Augmentation and Dictionary Word Recognition

During training, `add_typos(words, prob)` corrupts each word of length $\ge 4$ containing at least one alphabetic character independently with probability `prob` using `misspell`, which draws uniformly from five internal edits (`swap`, `drop`, `add`, `replace`, `scramble`) while preserving the first and last characters. Fresh typos are sampled every epoch while chunk labels remain unchanged.

At decode time (and optionally during training via `--spellfix-train`), `WordRecognizer` provides a non-neural, dictionary-based front end inspired by Pruthi et al. (2019):

- **Known-word bypass**: Tokens present in the training vocabulary or `/usr/share/dict/words` (including simple morphological stems stripping `-s`, `-es`, `-ed`, `-ing`, `-ly`, `-er`, `-ers`), acronyms, bracket tokens (`-LRB-`), and tokens with digits are left unchanged. Hyphenated tokens are corrected part by part (e.g., *third-qsarter* $\to$ *third-quarter*).
- **Candidate generation & ranking**: For an unknown token, candidates are known words sharing the same first and last character that are either (1) an exact internal-letter permutation (`by_key[(w[0], w[-1], sorted(w[1:-1]))]`, covering swaps and scrambles) or (2) one internal edit away (`drop`, `add`, `replace`, `swap`). Permutations are checked first; ties among in-training candidates break by highest training frequency.
- **Proper-noun guard & pass-through backoff**: Mid-sentence capitalized words are only mapped to words observed capitalized mid-sentence in training (preventing errors such as *Rohm and Haas* $\to$ *Room and Has*). Words without a valid candidate pass through unchanged, preserving casing.

### Emission-Cached Ensemble Selection (`answer/experiments/`)

Because running 21 fine-tuned models across multiple dev splits repeatedly on GPU is slow, ensemble search is decoupled into two stages:

1. `cache_emissions.py` runs each trained model once over five inputs—`clean_fix`, `noisy0_fix`, `noisy1_fix`, `clean_raw`, `noisy0_raw`—and saves per-sentence emission tensors plus CRF parameters to disk.
2. `select_ensemble.py` evaluates single models, top-$k$ sets ($k \in \{1, \dots, 6\}$), and greedy forward additions on CPU using the combined objective

$$
J(\mathcal{E}) = \frac{1}{2} \left( \text{FB1}(\mathcal{E}, \text{clean\_fix}) + \frac{\text{FB1}(\mathcal{E}, \text{noisy0\_fix}) + \text{FB1}(\mathcal{E}, \text{noisy1\_fix})}{2} \right)
$$

subject to $\text{FB1}(\mathcal{E}, \text{clean\_fix}) \ge 96.0$, and validates generalization with 10 random 80/20 sentence splits of dev.

---

## Experimental Results and Analysis

All metrics are exact span-level precision, recall, and `FB1` computed by `conlleval` on the CoNLL-2000 noisy dev set (23,663 tokens, 11,896 phrases).

### Frozen-Encoder Progression

When DistilBERT is kept strictly frozen, head expressiveness, structured CRF decoding, and explicit POS context drive massive gains (`bertchunker_frozen.ipynb` and `bertchunker_exp.py`):

| Frozen-Encoder Configuration (`distilbert-base-uncased`) | Precision (%) | Recall (%) | Dev FB1 |
| :--- | :---: | :---: | :---: |
| Linear head + softmax (`default.py`, 5 epochs, batch 16) | 58.77 | 64.38 | 61.45 |
| 1-layer MLP (256, GELU, dropout 0.0) + softmax | 71.66 | 76.76 | 74.12 |
| 2-layer MLP (256–256, GELU, dropout 0.2) + softmax | 73.30 | 77.77 | 75.47 |
| 2-layer MLP (256–256, GELU, dropout 0.0) + CRF | 79.26 | 82.40 | 80.80 |
| 2-layer MLP (256–256, GELU, dropout 0.0) + 32-d POS + CRF | 85.82 | 89.51 | 87.62 |
| 2-layer MLP (256–256, dropout 0.2) + $\pm 2$ POS window + CRF + 0.2 noise (`bertchunker_exp.py`, 20 epochs) | 94.55 | 94.86 | 94.70 |
| Retrained single model (dropout 0.2, `retrained-single-dropout20-dev.out`) | 94.90 | 94.73 | 94.81 |

*(For reference, a separate fine-tuned POS-convolution + CRF variant in `bertchunker_exp2.py` with word-level mean-pooled subwords reached 95.66 dev FB1: 95.43% P, 95.88% R.)*

### Fine-Tuned Encoder: Head $\times$ Output Layer $\times$ Typo Augmentation

Fine-tuning DistilBERT end-to-end (`bertchunker.py`, 5 epochs, batch 16, $\text{lr} = 5 \times 10^{-5}$) shifts the baseline from 61.45 to 90.67 (unmodified `default.py` with unfrozen encoder) and 91.02 (with epoch shuffling and masked padding loss). The $2 \times 2 \times 2$ comparison isolates each factor:

| Model (5 epochs, fine-tuned DistilBERT) | No Typo Aug. (`0.0`) | Typo Rate `0.2` |
| :--- | :---: | :---: |
| Linear head + softmax (baseline) | 91.02 | 94.43 |
| MLP head + softmax | 89.95 | 94.40 |
| Linear head + CRF | 91.25 | 94.75 |
| MLP head + CRF | 91.38 | 94.89 |

Three clear patterns emerge:

- **Typo augmentation is the dominant factor**, adding $+3.4$ to $+4.5$ FB1 across every head/decoder pair.
- **CRF consistently beats per-subword softmax** in all four pairs ($+0.23$ and $+0.32$ with linear; $+1.43$ and $+0.49$ with MLP).
- **The MLP head adds almost nothing when the encoder is fine-tuned**: it underperforms linear with softmax ($-1.07$ without typos, $-0.03$ with typos) and sits within run-to-run variance ($+0.13$, $+0.14$) with the CRF—in stark contrast to the $+12.67$ to $+14.02$ FB1 jump it provided under a frozen encoder.

### Tuning, Feature Ablations, and Typo Rate Sweep

Extending training to 10 epochs and sweeping misspelling rates, architecture options, and training on corrected text (`experiments.csv` and Round-2 runs in `bertchunker.ipynb`) yields:

| Head | CRF | Typo Rate | Epochs | Extra Options | Dev FB1 (Raw) | Dev FB1 (+Spellfix) | Test-Like Dev Mean (+Spellfix) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| linear | no | 0.0 | 5 | soft transitions (non-CRF) | 90.57 | — | — |
| linear | yes | 0.2 | 10 | — | 94.95 | — | — |
| linear | yes | 0.3 | 5 | — | 94.99 | 95.72 | 95.26 |
| mlp | yes | 0.3 | 10 | `--mix-layers` | 94.89 | — | — |
| mlp | yes | 0.3 | 10 | — | 95.21 | 95.94 | 95.33 |
| mlp | yes | 0.3 | 10 | `--lr-decay` | 95.38 | 95.94 | 95.58 |
| mlp | yes | 0.4 | 10 | `--char-lstm` | 95.17 | 95.60 | 95.26 |
| mlp | yes | 0.4 | 10 | `--lr-decay` | 95.48 | 96.06 | 95.48 |
| linear | yes | 0.4 | 10 | `--char-lstm` | 95.52 | 96.01 | 95.48 |
| mlp | yes | 0.4 | 10 | (default single model) | 95.53 | 95.93 | 95.31 |
| mlp | yes | 0.5 | 10 | `--lr-decay` | 95.40 | 95.76 | 95.35 |
| mlp | yes | 0.6 | 10 | `--lr-decay` | 95.46 | 95.86 | 95.56 |
| mlp | yes | 0.7 | 10 | `--lr-decay` | 95.10 | 95.53 | 95.18 |
| mlp | yes | 0.8 | 10 | `--lr-decay` | 95.20 | 95.39 | 94.99 |
| mlp | yes | 0.9 | 10 | `--lr-decay` | 94.72 | 95.08 | 94.68 |
| mlp | yes | 0.4 | 10 | `--lr-decay --spellfix-train` | 93.81 | **96.13** | 95.36 |
| mlp | yes | 0.5 | 10 | `--lr-decay --spellfix-train` | 93.98 | 96.10 | 95.39 |
| mlp | yes | 0.6 | 10 | `--lr-decay --spellfix-train --seed 2` | 94.14 | 96.07 | 95.49 |
| linear | yes | 0.6 | 10 | `--char-lstm --lr-decay --spellfix-train` | 94.03 | 96.06 | 95.37 |

Key observations from the sweep:

- **Typo rate sweet spot**: Robustness peaks at $p \in [0.4, 0.6]$. Pushing to $0.7$–$0.9$ degrades both dev (95.53 $\to$ 95.08 with spellfix) and test-like noisy dev (95.18 $\to$ 94.68). Under test-level noise without spelling correction, models trained at $p = 0.2$ drop by $2.26$–$2.56$ FB1, whereas models at $p = 0.4$ drop by $1.20$–$1.42$ and $p = 0.6$ drops by $1.06$.
- **Training on corrected text (`--spellfix-train`)**: Every `--spellfix-train` single model reaches 96.06–96.13 on dev with spellfix enabled, matching the clean/noisy decode distribution. However, they depend on the front end: disabling spellfix at decode time drops the `typo=0.6` `--spellfix-train` model to 93.95 on dev and 89.83 on `dev_noisier`.
- **Negative ablations**: `--mix-layers` lowered dev FB1 by $-0.32$ (94.89 vs. 95.21); `--lr-decay` was inconsistent ($+0.17$ at $p=0.3$, $-0.05$ at $p=0.4$); `--char-lstm` lowered the MLP model (95.17 vs. 95.53) at $2\times$ training time (slightly better on misspelled tokens, 95.68% vs. 95.52%, but worse on clean tokens, 97.04% vs. 97.29%).

### Spelling Correction and Ensembling Results

On 3,574 synthetic typos in `dev_noisier.txt`, `WordRecognizer` restores **67%**, leaves **27%** unchanged (mostly rare names without candidates), and miscorrects **6%**. It modifies 1,593 of 23,663 dev tokens (6.7%) and 4,488 of 23,714 test tokens (18.9%—nearly $3\times$ as many, led by high-frequency function/financial words like *taht* $\to$ *that*, *wth* $\to$ *with*, *siad* $\to$ *said*, *millin* $\to$ *million*).

Score-level CRF ensembling outperforms per-token majority voting (for the top 4 Round-1 models: 96.01 vs. 95.99; top 3: 95.96 vs. 95.92; top 5: 95.93 vs. 95.80) and gains $+0.5$ FB1 over the best single model. Comparing the Round-1 and Round-2 four-model ensembles:

| Ensemble | Members | Dev (+Fix) | Test-Like Dev 0 (+Fix) | Test-Like Dev 1 (+Fix) | Dev (Raw) | Test-Like Dev 0 (Raw) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Round-1 ensemble | `mlp_40`, `lin_40_char`, `mlp_40_decay`, `mlp_60_decay` | 96.19 | 95.82 | 95.66 | 96.01 | 94.82 |
| Final (Round-2) ensemble | `mlp_60_decay_sfx_s2`, `mlp_40_char`, `mlp_60_decay`, `mlp_50_decay_sfx` | **96.44** | **95.99** | **96.01** | 95.37 | 93.46 |

On full dev, the final Round-2 ensemble achieves **96.44 FB1** (**96.33% precision**, **96.55% recall**, **97.62% token accuracy**, 11,485 of 11,896 gold phrases exact).

To guard against selection overfitting on dev, `select_ensemble.py` was run across 10 random 80/20 sentence splits:

| Strategy Evaluated on Held-Out 20% | Dev Mean (Min–Max) | Test-Like Dev Mean (Min–Max) |
| :--- | :---: | :---: |
| Ensemble chosen on 80% | 96.35 (95.79–96.84) | 95.90 (95.13–96.53) |
| Best single model chosen on 80% | 96.01 (95.31–96.72) | 95.53 (94.73–96.09) |
| Round-1 ensemble (chosen on full dev) | 96.34 (95.88–96.92) | 95.97 (95.52–96.67) |

The held-out mean (96.35 clean, 95.90 noisy) confirms that the 96+ performance holds out-of-sample, while showing that roughly $+0.1$ of the 96.44 full-dev score reflects selection optimism.

### Per-Chunk-Type Performance, BIO Validity, and Error Analysis

Breaking down dev FB1 by phrase type shows where each component contributes:

| Chunk Type | Gold Count | Linear + Softmax (`0.0`) | Linear + CRF (`0.0`) | MLP + CRF (`0.4`, 10 ep) | Round-1 Ensemble (Raw) | Final Ensemble (+Fix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NP` | 6,237 | 91.77 | 91.74 | 96.14 | 96.65 | 97.09 |
| `PP` | 2,441 | 95.55 | 95.76 | 98.08 | 98.43 | 98.43 |
| `VP` | 2,304 | 89.92 | 90.30 | 96.10 | 96.18 | 96.85 |
| `ADVP` | 398 | 74.75 | 75.93 | 80.41 | 82.60 | 83.98 |
| `SBAR` | 237 | 81.43 | 84.45 | 90.64 | 92.14 | 93.45 |
| `ADJP` | 226 | 74.22 | 76.04 | 82.12 | 82.65 | 82.46 |
| `PRT` | 45 | 76.54 | 77.11 | 73.79 | 77.23 | 78.35 |
| `CONJP` | 7 | 61.54 | 66.67 | 76.92 | 75.00 | 70.59 |
| `INTJ` | 1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

- **CRF transition learning**: Inspecting the averaged CRF transition matrix of the final ensemble shows that the model learns BIO grammar directly from data—every illegal transition into `I-X` scores between $-3.0$ and $-6.6$, and `start[I-NP]` is $-3.92$ vs. $+1.11$ for `start[B-NP]`. Positive diagonal entries for `B-X -> B-X` (e.g., `+1.91` for `B-NP -> B-NP`) arise because multi-subword words duplicate their `B-X` tag across subwords.
- **Illegal `I-` transitions**: Per-subword softmax emits 57–112 illegal `I-` tags on dev (0 exist in gold). The CRF drops this to 24 without typos, 2 with `typo=0.2`, and **0** for the 4-model ensembles. Adding hard BIO constraints during Viterbi removes only 3 of 26 illegal tags on a no-typo CRF (`91.12 -> 91.13` FB1); the remaining 23 occur because constraints act on subwords while words take their first subword's tag (if a word's subwords receive `O` then `B-NP`, a following `I-NP` is subword-legal but word-illegal).
- **Misspelled vs. clean token accuracy**: On the 2,501 dev tokens (10.6%) flagged as unknown/misspelled, token tag accuracy rises from **83.01%** (no-typo linear+CRF, where 34% of all errors fall on these tokens) to **95.52%** (best single model), **96.12%** (Round-1 ensemble), and **96.80%** (Round-1 ensemble + spellfix). Even an oracle fixing all flagged tokens would cap the Round-1 ensemble at 96.55 FB1—85% of remaining errors lie on correctly spelled tokens.
- **Dominant error modes**: Of the 630 token errors made by the raw Round-1 ensemble, 30% are boundary disagreements on noun phrases (`B-NP`/`I-NP`: 122 errors; `I-NP`/`O`: 66 errors), driven by Penn Treebank coordination conventions (*a building [and] forest products concern*), pre-modifier boundaries (*apart from its [highly] [profitable] Hill's*), and occasional boundary typos (*$ 69 [eaxch]*).

---

## Takeaways and Failure Modes

1. **Encoder freezing fundamentally changes head and feature value.** With DistilBERT frozen, an MLP head adds $+12.7$ to $+14.0$ FB1 over a linear probe and explicit POS windows + CRF carry the model to 94.70 FB1. Once DistilBERT is fine-tuned, its own top layers adapt to chunking, making deeper MLP heads neutral and layer mixing (`--mix-layers`) slightly harmful ($-0.32$ FB1).
2. **A "soft transition" heuristic is not a CRF.** Applying a transition matrix to the previous subword's softmax probabilities with per-subword NLL and greedy argmax scored 90.57 FB1 with 93 illegal `I-` tags—worse than the linear softmax baseline (91.02). True sequence-level normalization (forward algorithm) and joint decoding (Viterbi) are essential.
3. **Match training noise and preprocessing to test severity.** Because test noise is nearly double dev noise (46.5% vs. 25.4% unknown 4+ char words), training at higher typo rates ($0.4$–$0.6$) and pairing dictionary-based spelling correction with `--spellfix-train` preserves accuracy under heavy corruption (+1.00 FB1 on test-like dev), whereas pushing synthetic noise to $0.7$–$0.9$ hurts both clean and noisy regimes.
4. **Account for run-to-run variance and subword-level constraints.** Repeated GPU runs of the same configuration span 91.12–91.29 FB1 ($\approx 0.2$ FB1 noise), and changing the random seed shifts scores by $0.2$–$0.3$ FB1. Differences smaller than $0.2$ on single runs should not be over-interpreted. Finally, enforcing BIO constraints strictly at the word level—either by word-level pooling before the CRF (as in `bertchunker_exp.py`) or by tying subword tags during Viterbi—is cleaner than first-subword projection after subword-level Viterbi.
