---
title: Attention-Based Neural Machine Translation and Beam Search Decoding
course: CMPT 413/713
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/neural-machine-translation-attention.html"
published_date: 2026-12-05
slug: neural-machine-translation-attention
publish_target: blog
date: 2026-11-14
updated: 2026-12-05
tags:
  - cmpt413
  - nlp/machine-translation
  - seq2seq
  - attention
---

# Attention-Based Neural Machine Translation and Beam Search Decoding

## Problem and Motivation

Sequence-to-sequence (Seq2Seq) neural machine translation maps a variable-length source sentence $x = (x_1, \dots, x_{T_{\text{src}}})$ into a target sentence $y = (y_1, \dots, y_{T_{\text{tgt}}})$—here translating German (`de`) into English (`en`). A pure encoder–decoder architecture without dynamic alignment forces the entire source sentence into a single fixed-size summary vector, which degrades rapidly on longer clauses and causes severe lexical drift.

Even when a model has been trained with an attention mechanism, inference-time quality depends heavily on two components:

1. **Dynamic source alignment**: Replacing learned attention weights with a static average over encoder states destroys the correspondence between decoder steps and source positions.
2. **Search and vocabulary handling at decoding time**: Greedy decoding commits irreversibly to the locally highest-probability token at each step, while closed word-level vocabularies emit `<unk>` whenever rare words, numbers, or proper nouns fall outside the training lexicon.

This note documents an end-to-end inference and decoding pipeline for a pretrained bidirectional GRU Seq2Seq model (`seq2seq_E049.pt`, evaluated without retraining), progressing from a uniform-attention greedy baseline to Bahdanau (additive) attention, length-normalized beam search, and attention-guided `<unk>` replacement.

## Mathematical and Architectural Foundations

### Tokenization and Sequence Layout

Source German sentences and target English sentences are lowercased and tokenized with spaCy (`de_core_news_sm` and `en_core_web_sm`), then wrapped with boundary tokens `<sos>` (index 1) and `<eos>` (index 2), alongside `<pad>` (index 0) and `<unk>` (index 3). Both vocabularies are built from the training corpus with discrete token embeddings (see [[01a_history_and_representations]]). Unlike `batch_first` Transformer conventions, the recurrent modules operate in **sequence-first** tensor layout $(T, B, H)$, where $T$ is sequence length, $B$ is batch size, and $H$ is hidden dimension.

### Bidirectional GRU Encoder and Unidirectional Decoder

The model architecture uses $d_{\text{emb}} = 256$, $H = 256$, $L = 2$ recurrent layers, dropout $0.2$, and maximum decoding length $50$:

- **Encoder**: An embedding layer maps source indices to $\mathbb{R}^{d_{\text{emb}}}$ and feeds a 2-layer bidirectional GRU. At each source position $i \in \{1, \dots, T_{\text{src}}\}$, the forward and backward top-layer hidden states are combined by elementwise summation rather than concatenation:

$$h_i^{\text{enc}} = \overrightarrow{h}_i + \overleftarrow{h}_i \in \mathbb{R}^{H}.$$

  This yields `encoder_out` of shape $(T_{\text{src}}, B, H)$ and `encoder_hidden` of shape $(2L, B, H)$.

- **Decoder state initialization**: Before the first decoding step, the 2-layer unidirectional decoder initializes its hidden state from the last $L$ slices of the encoder's final hidden tensor (`encoder_hidden[-decoder.n_layers:]`), which in PyTorch's `(num_layers * num_directions, B, H)` layout selects the forward and backward final states of the top encoder layer.

- **Decoder step**: At step $t$, the decoder embeds the previous target token $y_{t-1}$ into $e_{t-1} \in \mathbb{R}^{d_{\text{emb}}}$, computes a context vector $c_t \in \mathbb{R}^{H}$ by attending over all encoder states using the top-layer decoder state $s_{t-1} = h_{t-1}^{\text{dec}, (L)}$, updates the 2-layer GRU with the concatenated input $[e_{t-1}; c_t] \in \mathbb{R}^{d_{\text{emb}} + H}$, and projects the concatenated GRU output and context $[o_t; c_t] \in \mathbb{R}^{2H}$ through a linear layer into target vocabulary logits $z_t \in \mathbb{R}^{|V_{\text{tgt}}|}$ (followed by softmax for token probabilities; see [[04_neural_networks]]):

$$o_t, h_t^{\text{dec}} = \operatorname{GRU}\!\left([e_{t-1}; c_t],\, h_{t-1}^{\text{dec}}\right), \qquad z_t = W_{\text{out}} [o_t; c_t] + b_{\text{out}}.$$

### Uniform-Attention Baseline vs. Bahdanau (Additive) Attention

In the broken baseline, attention ignores both the encoder representations and the decoder state, assigning uniform weight $\alpha_{t,i} = 1 / T_{\text{src}}$ to every source position and returning the unweighted mean of encoder states:

$$c_t^{\text{uniform}} = \frac{1}{T_{\text{src}}} \sum_{i=1}^{T_{\text{src}}} h_i^{\text{enc}}.$$

Because the checkpoint was trained with learned additive attention, collapsing $c_t$ into a static mean discards positional alignment across the entire translation.

In Bahdanau (additive) attention, three bias-free linear projections—$W_{\text{enc}} \in \mathbb{R}^{H \times H}$, $W_{\text{dec}} \in \mathbb{R}^{H \times H}$, and $v_{\text{att}} \in \mathbb{R}^{H}$—score the compatibility between each encoder state $h_i^{\text{enc}}$ and the current top-layer decoder state $s_t$:

$$e_{t,i} = v_{\text{att}}^\top \tanh\!\left(W_{\text{enc}} h_i^{\text{enc}} + W_{\text{dec}} s_t\right)$$

$$\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{j=1}^{T_{\text{src}}} \exp(e_{t,j})}$$

$$c_t = \sum_{i=1}^{T_{\text{src}}} \alpha_{t,i}\, h_i^{\text{enc}}.$$

Here "additive" refers to summing the projected encoder and decoder representations before applying $\tanh$ and reducing to a scalar score $e_{t,i}$, whereas the context vector $c_t$ is a convex combination of the unprojected encoder states $h_i^{\text{enc}}$.

### Length-Normalized Beam Search

Greedy decoding chooses $\hat{y}_t = \arg\max_{w} \log P(w \mid \hat{y}_{<t}, x)$ at every step, which cannot recover from an early suboptimal choice. Beam search maintains the top-$K$ partial hypotheses at each step, accumulating exact sequence log-probabilities:

$$\operatorname{score}(y_{1:L}) = \sum_{t=1}^{L} \log P(y_t \mid y_{<t}, x).$$

Because every log-probability is non-positive, raw cumulative scores monotonically decrease with length and bias search toward premature `<eos>` emission. To counteract this, candidate hypotheses are ranked using a GNMT-style length penalty with $\alpha_{\text{lp}} = 0.6$:

$$\operatorname{LP}(y) = \left(\frac{5 + L}{6}\right)^{0.6}, \qquad \operatorname{rank}(y) = \frac{\operatorname{score}(y)}{\operatorname{LP}(y)},$$

where $L = \max(1, |\text{tokens}| - 1)$ counts the generated tokens after `<sos>`.

### Attention-Guided `<unk>` Replacement

Word-level models replace rare or out-of-vocabulary words with `<unk>`. When the winning beam emits `<unk>` at step $t$, the attention distribution $\alpha_t$ provides a soft alignment back to the source sentence. Restricting candidate positions to non-special source tokens $\mathcal{V}_{\text{src}} = \{i : x_i \notin \{\texttt{<pad>}, \texttt{<sos>}, \texttt{<eos>}\}\}$, the post-processor selects the highest-attention source index and copies that source token into the hypothesis:

$$i^* = \arg\max_{i \in \mathcal{V}_{\text{src}}} \alpha_{t,i}, \qquad \hat{y}_t \leftarrow x_{i^*}.$$

## Implementation Details

### Sequence-First Additive Attention (`AttentionModule`)

In `AttentionModule`, `encoder_out` arrives with shape `(T, B, H)` and `decoder_hidden` (`decoder_hidden[-1:]` from the decoder) arrives with shape `(1, B, H)`. Broadcasting `W_dec(decoder_hidden)` along the sequence axis `dim=0` computes all source scores in a single fused tensor addition, followed by softmax over `dim=0` and batched matrix multiplication (`torch.bmm`) to form the context vector:

```python
class AttentionModule(nn.Module):
    def __init__(self, attention_dim):
        super(AttentionModule, self).__init__()
        self.W_enc = nn.Linear(attention_dim, attention_dim, bias=False)
        self.W_dec = nn.Linear(attention_dim, attention_dim, bias=False)
        self.V_att = nn.Linear(attention_dim, 1, bias=False)

    def calcAlpha(self, decoder_hidden, encoder_out):
        enc_proj = self.W_enc(encoder_out)                    # (T, B, H)
        dec_proj = self.W_dec(decoder_hidden)                 # (1, B, H)
        scores = self.V_att(torch.tanh(enc_proj + dec_proj)).squeeze(2)  # (T, B)
        return torch.nn.functional.softmax(scores, dim=0)     # (T, B)

    def forward(self, decoder_hidden, encoder_out):
        alpha = self.calcAlpha(decoder_hidden, encoder_out)   # (T, B)
        weights = alpha.transpose(0, 1).unsqueeze(1)          # (B, 1, T)
        encoder = encoder_out.transpose(0, 1)                 # (B, T, H)
        context = torch.bmm(weights, encoder).transpose(0, 1) # (1, B, H)
        return context, weights.squeeze(1)                    # (1, B, H), (B, T)
```

**Padding mask boundary condition**: Because inference via `loadTestData` runs with `batch_size = 1`, source tensors contain no `<pad>` tokens—only `<sos>`, content tokens, and `<eos>`—so `calcAlpha` does not apply an explicit `<pad>` mask. If extended to multi-sentence batched decoding with right-padded inputs, padding positions must be filled with $-\infty$ before `softmax(scores, dim=0)` so padded positions receive zero attention mass.

### Beam Search Decoder (`beamSearchDecoder`)

`beamSearchDecoder` iterates over each sentence in the batch under `torch.no_grad()`, slicing `sample_encoder` as `(T_src, 1, H)` and `sample_hidden` as `(n_layers, 1, H)` to preserve the batch dimension expected by the GRU decoder. Each hypothesis stores its token history, cumulative log-probability, GRU hidden state, per-step attention vectors, and `finished` flag:

```python
def rank_score(hypothesis):
    generated_length = max(1, len(hypothesis["tokens"]) - 1)
    length_penalty = ((5.0 + generated_length) / 6.0) ** 0.6
    return hypothesis["score"] / length_penalty
```

At each decoding step up to `maxLen = 50`:

1. Finished hypotheses (already terminated by `<eos>`) are carried directly into `candidates` without invoking the decoder.
2. Active hypotheses pass only their most recent token `hypothesis["tokens"][-1]` and saved `hypothesis["hidden"]` into `decoder(...)`, compute `log_softmax(logits[0, 0], dim=-1)`, and expand the top-$K$ next tokens (`K = min(beam_size, vocab_size)`).
3. All candidates are sorted by `rank_score` in descending order and pruned to `beam_size`.
4. Decoding terminates early as soon as every retained beam has `finished == True`.

The final script (`neuralmt.py`) runs single-checkpoint inference with `seq2seq_E049.pt` and `beam_size = 8` in its CLI entry point (while `beamSearchDecoder` and `translate` default to `beam_size = 5`). Multi-checkpoint ensembling across the other available checkpoints (`seq2seq_E045.pt`–`seq2seq_E048.pt`) was not implemented.

### Post-Processing and Attention Alignment Visualization

In `translate()`, each winning hypothesis's token IDs are paired with its recorded per-step attention vectors (`attention_steps`). Iteration stops at `<eos>`. Normal tokens are decoded via `tgt_itos[token_id]`, whereas `<unk>` tokens look up the source position with maximum attention weight among `valid_source_positions` (excluding `<pad>`, `<sos>`, and `<eos>`) and substitute `src_itos[source_ids[aligned_pos]]`.

For qualitative inspection, `utils.py` also provides `alphaPlot(alpha, output, source)`, which renders a source-by-target attention heatmap using `seaborn.heatmap` for visual verification of alignment structure.

## Experimental Results

All evaluations use the pretrained `seq2seq_E049.pt` checkpoint without retraining. Translation quality is measured with corpus-level SacreBLEU (`force=True`, `lowercase=True`, `tokenize='none'`) on the German-to-English development set (1,305 sentences; 24,902 reference tokens) and test set (1,080 sentences).

### Architecture and Decoding Progression on Dev

| Configuration | Dev BLEU | $n$-gram Precisions (1/2/3/4) | BP | Ratio | Hyp / Ref Len |
| :--- | ---: | :--- | ---: | ---: | :--- |
| Uniform attention + greedy | 1.86 | 48.5 / 9.4 / 2.3 / 0.5 | 0.383 | 0.510 | 12,699 / 24,902 |
| Bahdanau attention + greedy | 14.24 | 60.3 / 26.0 / 12.7 / 6.6 | 0.749 | 0.775 | 19,310 / 24,902 |
| Bahdanau attention + beam (`K=5`) + LP + `<unk>` copy | 15.84 | 61.5 / 28.2 / 14.5 / 7.8 | 0.752 | 0.778 | 19,384 / 24,902 |
| Bahdanau attention + beam (`K=8`) + LP + `<unk>` copy | 16.10 | — | — | — | — |

Key quantitative takeaways:

- **Attention dominates the gain (+12.38 BLEU)**: Replacing static mean pooling with learned Bahdanau attention lifts dev BLEU from **1.86** to **14.24**, increases 4-gram precision more than thirteen-fold (0.5% to 6.6%), and raises the hypothesis-to-reference length ratio from 0.510 to 0.775.
- **Inference-time decoding adds +1.60 to +1.86 BLEU with zero retraining**: Adding length-normalized beam search and attention-guided `<unk>` replacement improves dev BLEU from **14.24** to **15.84** at `beam_size = 5` (boosting 1/2/3/4-gram precisions across the board) and to **16.10** at `beam_size = 8`. Because beam search, length normalization, and `<unk>` replacement were evaluated jointly, the +1.60 BLEU gain at `K=5` reflects their combined effect rather than isolated ablations.

### Beam Width vs. Inference Latency Trade-Off on Dev

| Beam Size ($K$) | Dev BLEU | Wall Time (1,305 sentences) | Throughput |
| ---: | ---: | ---: | ---: |
| 3 | 15.64 | 5m 19s | 4.08 it/s |
| 4 | 15.83 | 7m 02s | 3.09 it/s |
| 5 | 15.84 | — | — |
| 6 | 16.00 | 11m 41s | 1.86 it/s |
| 8 | 16.10 | 17m 00s | 1.28 it/s |

Increasing beam width yields steady but diminishing BLEU gains (+0.46 BLEU from $K=3$ to $K=8$) while scaling inference time roughly linearly with $K$ (3.2$\times$ slower from $K=3$ to $K=8$), because each active beam runs an independent sequential decoder step.

### Cross-Platform Dev and Test Verification (`beam_size = 8`)

Independent end-to-end runs of the `beam_size = 8` pipeline on two environments confirmed consistent scores above 16 BLEU on dev and above 20 BLEU on test:

| Environment | Dev BLEU (1,305 sent.) | Test BLEU (1,080 sent.) |
| :--- | ---: | ---: |
| macOS | 16.0976 | 20.4669 |
| Windows 11 (Ubuntu/WSL) | 16.0990 | 20.4887 |

The cross-platform delta is 0.0014 BLEU on dev and 0.0218 BLEU on test, reflecting minor floating-point tie-breaking differences during beam ranking across execution environments.

### Qualitative Translation Comparison

Inspecting early development-set translations illustrates how each stage changes output fluency:

- **Uniform baseline**: Collapses into short fragments and degenerate loops (`"so , the the , the the , , the the , , the the , ,"`, `"later , later later later later..."`), matching its low brevity penalty (`BP = 0.383`).
- **Bahdanau attention + greedy**: Recovers grammatical clauses and domain vocabulary (`"i was a and studied clinical psychology ."`), though dropped words and local repetitions remain.
- **Bahdanau attention + beam search + `<unk>` replacement**: Produces more fluent, complete clauses (`"i was confused and studied clinical psychology ."`, `"my first business was a a first patient ."`), while still occasionally exhibiting word duplication.

## Takeaways and Failure Modes

1. **Pretrained weights require exact structural fidelity**: Even with all encoder, decoder, and attention parameters loaded from the checkpoint, a single architectural shortcut (mean-pooling encoder states instead of applying `W_enc`, `W_dec`, and `V_att`) reduces dev BLEU from 14.24 to 1.86.
2. **Inference-time decoding has high leverage, with clear latency trade-offs**: Without touching model weights, length-normalized beam search plus `<unk>` copying adds +1.86 BLEU over greedy decoding (`14.24 -> 16.10` on dev; `20.47–20.49` on test). However, because the loop evaluates each beam sequentially in Python, `beam_size = 8` takes 17 minutes for 1,305 sentences; batching all $K$ active beams into a single tensor of batch dimension $K$ would cut per-step overhead substantially.
3. **Residual repetition and under-generation**: Even at `beam_size = 5`, the hypothesis-to-reference length ratio remains `0.778` (`BP = 0.752`), and outputs still contain local repetitions (`"a a"`, `"about about"`, `"i i i"`). Adding a coverage penalty, $n$-gram repetition blocking, or tuning the length-penalty exponent $\alpha_{\text{lp}}$ directly addresses both failure modes.
4. **Vocabulary-lookup limitation in `<unk>` replacement**: Copying `src_itos[source_ids[aligned_pos]]` resolves `<unk>` only when the aligned source word is present in `srcLex` and transfers verbatim to English (such as proper names or numbers). If the source word itself was mapped to `<unk>` during tokenization, looking it up in `src_itos` still produces `<unk>`; retaining raw pre-vocabulary source tokens is necessary for true OOV copying.
5. **Unmasked special tokens and unbatched assumptions**: In `beamSearchDecoder`, `<sos>` and `<pad>` are not explicitly masked to $-\infty$ before `topk` (the masking lines remain commented out), and `calcAlpha` omits a `<pad>` attention mask because evaluation uses `batch_size = 1`. Generalizing to batched inference requires explicit source padding masks and forbidden-token log-probability masking.
