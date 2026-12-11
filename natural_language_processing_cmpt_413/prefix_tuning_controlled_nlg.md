---
title: Prefix-Tuning for Controlled Table-to-Text Generation
course: CMPT 413/713
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/prefix-tuning-controlled-nlg.html"
published_date: 2026-12-05
slug: prefix-tuning-controlled-nlg
publish_target: blog
date: 2026-11-28
updated: 2026-12-05
tags:
  - cmpt413
  - nlp/prefix-tuning
  - peft
  - nlg
---

# Prefix-Tuning for Controlled Table-to-Text Generation

## Problem and Motivation

Table-to-text generation maps a structured set of key–value attributes into a short, fluent natural-language description while remaining strictly faithful to the input facts. In the restaurant domain (`e2e_nlg_cleaned`), each input record is a pipe-delimited list of attributes—for example:

```text
name : Alimentum | area : city centre | family friendly : no
```

A faithful realization must preserve every provided attribute (such as the name, location, and negative polarity of `family friendly`) without hallucinating unmentioned details, even though surface phrasing can vary widely.

Prompting a small pretrained causal language model such as `distilgpt2` directly with a static instruction (`"Convert the following table into English text: "`) fails completely: without task adaptation, the model treats the prompt as arbitrary web text and drifts into unrelated continuations (such as software release notes), scoring **1.11 BLEU** on the 547-input development split. At the same time, full fine-tuning requires storing a separate ~82M-parameter copy of the model for every downstream task.

**Prefix-tuning** resolves this trade-off by freezing the entire pretrained backbone and learning a tiny sequence of continuous virtual key–value vectors prepended to every Transformer attention layer. Paired with deterministic beam search, trigram blocking, length control, and slot-coverage reranking, adapting just **46,080 parameters (~0.056% of the combined model)** lifts development-set performance from **1.11 BLEU** to **39.36 BLEU** (+38.25 points).

---

## Mathematical and Architectural Foundations

### Autoregressive Causal Language Modeling Objective

A decoder-only Transformer models the joint probability of a token sequence autoregressively (see [[01b_language_models]]). Given a frozen pretrained language model parameterized by $\theta$ and a trainable prefix parameterized by $\phi$, each training example concatenates the formatted instruction and attribute table $x_{\text{prompt}}$ with its reference description $y = (y_1, \dots, y_T)$ and end-of-sequence marker.

Training minimizes the negative log-likelihood strictly over target continuation tokens $\mathcal{T}_{\text{target}}$, masking out both left-padding and prompt tokens so gradients only teach the model to generate the description:

$$
\mathcal{L}(\phi) = -\sum_{t \in \mathcal{T}_{\text{target}}} \log p_{\theta, \phi}\!\left(y_t \mid x_{\text{prompt}}, y_{<t}\right)
$$

Because $\theta$ is frozen, only $\phi$ receives gradient updates.

### Continuous Prefix Injection Across Transformer Layers

In `distilgpt2` ($L = 6$ Transformer layers, hidden dimension $d = 768$, $H = 12$ attention heads of dimension $d_h = 64$), prefix-tuning prepends $m$ continuous virtual prefix vectors to the keys and values at every layer $\ell \in \{1, \dots, L\}$ via `past_key_values`:

$$
P_K^{(\ell)} \in \mathbb{R}^{m \times d}, \qquad P_V^{(\ell)} \in \mathbb{R}^{m \times d}
$$

For an input hidden sequence $H^{(\ell)} \in \mathbb{R}^{T \times d}$ with layer projections $Q^{(\ell)} = H^{(\ell)} W_Q^{(\ell)}$, $K^{(\ell)} = H^{(\ell)} W_K^{(\ell)}$, and $V^{(\ell)} = H^{(\ell)} W_V^{(\ell)}$, the key and value matrices are augmented by vertical concatenation:

$$
\tilde{K}^{(\ell)} = \begin{bmatrix} P_K^{(\ell)} \\ K^{(\ell)} \end{bmatrix} \in \mathbb{R}^{(m + T) \times d}, \qquad \tilde{V}^{(\ell)} = \begin{bmatrix} P_V^{(\ell)} \\ V^{(\ell)} \end{bmatrix} \in \mathbb{R}^{(m + T) \times d}
$$

Each attention head $h \in \{1, \dots, H\}$ computes causal self-attention over the augmented sequence, where all real tokens may attend to all $m$ prefix positions while obeying the causal mask $M$ over real tokens:

$$
\operatorname{Attn}_h^{(\ell)} = \operatorname{softmax}\!\left(\frac{Q_h^{(\ell)} \big(\tilde{K}_h^{(\ell)}\big)^\top}{\sqrt{d_h}} + M\right) \tilde{V}_h^{(\ell)}
$$

Unlike discrete prompt tuning (which only modifies input embeddings at layer 1), injecting virtual keys and values at every layer steers internal attention distributions throughout the entire depth of the network.

### Direct Parameterization vs. MLP Reparameterization

There are two standard ways to parameterize the prefix tensor $P_\phi \in \mathbb{R}^{m \times (2 L d)}$:

1. **Direct parameterization (`prefix_projection=False`)**: Optimize the embedding table $P_\phi$ directly. The trainable parameter count is:

$$
|\phi_{\text{direct}}| = m \cdot 2 L d
$$

   For `distilgpt2` ($L = 6$, $d = 768$) and $m = 5$ virtual tokens, this yields $5 \times 2 \times 6 \times 768 = 46{,}080$ trainable parameters ($\approx 0.056\%$ of the combined model).

2. **MLP reparameterization (`prefix_projection=True`)**: Store a lower-dimensional embedding table $P'_\phi \in \mathbb{R}^{m \times d}$ and project it through a two-layer feedforward network (see [[04_neural_networks]]) with $\tanh$ nonlinearity during training:

$$
P_\phi = W_2 \tanh\!\left(W_1 P'_\phi + b_1\right) + b_2
$$

   where $W_1 \in \mathbb{R}^{d_{\text{proj}} \times d}$ and $W_2 \in \mathbb{R}^{(2 L d) \times d_{\text{proj}}}$. After training, the MLP can be discarded and only the materialized tensor $P_\phi$ is needed for inference. While MLP reparameterization can stabilize larger prefix-tuning setups, our empirical sweep on `distilgpt2` found that direct parameterization converged to substantially lower training loss and much higher BLEU under the learning rates tested.

### Evaluation Metric

Generated descriptions are evaluated with sentence-level SacreBLEU (`effective_order=True`) against the full set of human reference descriptions $\mathcal{R}_i$ for each input record $i \in \{1, \dots, N\}$, averaged uniformly on a 0–100 scale:

$$
\text{BLEU}_{\text{mean}} = \frac{1}{N} \sum_{i=1}^{N} \text{SacreBLEU}_{\text{eff}}\!\left(\hat{y}_i, \mathcal{R}_i\right)
$$

| Split | Inputs | Reference descriptions | Role |
| :--- | ---: | ---: | :--- |
| Small | 10 | 137 | Rapid sanity check (subset of dev) |
| Development | 547 | 4,672 | Hyperparameter tuning, ablations, error analysis |
| Test | 630 | Withheld | Held-out evaluation split |

---

## Implementation Details

### Data Preprocessing and Left-Padding

The training pipeline loads the `e2e_nlg_cleaned` training split (`2,096` batches per epoch at batch size 16) and formats each record using the prompt template:

- **Input**: `f"Convert the following table into English text: {meaning_representation} {bos_token} "`
- **Target**: `f"{human_reference} {eos_token}"`, followed by `pad_token_id` (aliased to `eos_token_id`, since GPT-2 has no dedicated padding token).

Each sequence is concatenated and **left-padded** to a fixed `max_length = 150`. Both left-padding positions and input prompt positions are assigned label `-100` so PyTorch's cross-entropy loss ignores them:

```python
for i in range(batch_size):
    sample_input_ids = model_inputs["input_ids"][i]
    label_input_ids = labels["input_ids"][i] + [self.tokenizer_pad_token_id]
    model_inputs["input_ids"][i] = sample_input_ids + label_input_ids
    labels["input_ids"][i] = [-100] * len(sample_input_ids) + label_input_ids
    model_inputs["attention_mask"][i] = [1] * len(model_inputs["input_ids"][i])

for i in range(batch_size):
    sample_input_ids = model_inputs["input_ids"][i]
    label_input_ids = labels["input_ids"][i]
    pad_len = max_length - len(sample_input_ids)
    model_inputs["input_ids"][i] = [self.tokenizer_pad_token_id] * pad_len + sample_input_ids
    model_inputs["attention_mask"][i] = [0] * pad_len + model_inputs["attention_mask"][i]
    labels["input_ids"][i] = [-100] * pad_len + label_input_ids
```

### PEFT Prefix-Tuning Setup and Optimization

The model wraps `AutoModelForCausalLM.from_pretrained("distilgpt2")` with Hugging Face `peft`:

```python
peft_config = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=self.virtualtokens,
    prefix_projection=self.prefixprojection,
)
model = get_peft_model(model, peft_config)

optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)
lr_scheduler = get_linear_schedule_with_warmup(
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=(len(data_loaders["train"]) * self.epochs),
)
```

Key training implementation details:

- **Device dispatch**: Automatically selects CUDA, Apple Silicon MPS (`torch.backends.mps.is_available()`), or CPU, enabling `pin_memory` only on CUDA.
- **Checkpointing**: Saves a lightweight PEFT adapter directory (~200 KB) after every epoch so intermediate epochs can be evaluated independently.
- **CLI hygiene**: Fixed a starter-code bug where `--virtualtokens` had `type=bool` instead of `type=int`.

### Batched Beam Search and Slot-Coverage Reranking

The untuned baseline decoded one record at a time with stochastic beam search (`do_sample=True`, `num_beams=5`, `top_p=0.9`, `temperature=1.0`, `max_new_tokens=50`). The final decoder replaces this with three targeted improvements:

1. **Left-padded batched generation**: Sets `tokenizer.padding_side = 'left'` and decodes `decodebatchsize = 16` inputs together, slicing the generated continuation directly by token index (`outputs[:, inputs["input_ids"].shape[1]:]`) rather than brittle string replacement.
2. **Deterministic constrained beam search**: Uses `do_sample=False`, `num_beams=10`, `num_return_sequences=10`, `no_repeat_ngram_size=3` (to prevent phrase loops such as *"near the river near the river ..."*), and `max_new_tokens=25` (matching the ~26-word average length of E2E references).
3. **Slot-coverage and hallucination reranking**: Before decoding an input file, the decoder parses all records to collect `slot_vocab[k]`, the set of values observed for each slot $k$ in that file. For each candidate hypothesis $c$ among the 10 beams, it computes a normalized substring score over the 7 string-matchable slots $\mathcal{K} = \{\texttt{name}, \texttt{near}, \texttt{food}, \texttt{area}, \texttt{Type}, \texttt{price}, \texttt{customer rating}\}$:

$$
\operatorname{score}(x, c) = \underbrace{\left|\{k \in \mathcal{K} : k \in S(x) \land \operatorname{norm}(S(x)_k) \subseteq \operatorname{norm}(c)\}\right|}_{\text{covered input slots}} - \underbrace{\sum_{k \in \mathcal{K}} \left|\{v \in V_k : \operatorname{norm}(v) \subseteq \operatorname{norm}(c) \land \forall o \in S(x),\; \operatorname{norm}(v) \not\subseteq \operatorname{norm}(o)\}\right|}_{\text{hallucinated values from other records}}
$$

Text normalization lowercases strings, collapses whitespace, and strips the space after `£` (`£ 30` $\to$ `£30`). The reranker picks the candidate maximizing `(score(x, c), -beam_rank)`, using beam order to break ties:

```python
def candidate_score(self, src, hyp):
    """(#input slot values mentioned) - (#values of other inputs mentioned, i.e. hallucinations)"""
    slots = self.parse_slots(src)
    h = self._norm(hyp)
    own = [self._norm(v) for v in slots.values()]
    covered = hallucinated = 0
    for k in self.RERANK_SLOTS:
        if k in slots and self._norm(slots[k]) in h:
            covered += 1
        for v in self.slot_vocab.get(k, ()):
            nv = self._norm(v)
            if nv in h and not any(nv in o for o in own):
                hallucinated += 1
    return covered - hallucinated
```

The boolean `family friendly` slot is intentionally excluded from substring matching because `yes`/`no` values require negation-aware verification.

---

## Experimental Results and Ablations

Final training and evaluation runs were conducted on Ubuntu (WSL) with an NVIDIA GeForce RTX 4090 (PyTorch 2.15.0+cu132, Transformers 4.57.6, PEFT 0.21.3, SacreBLEU 2.6.0). The untuned baseline used random seed 42; the final decoder is fully deterministic.

### End-to-End Performance

| System | Small BLEU (10 inputs) | Dev BLEU (547 inputs) |
| :--- | ---: | ---: |
| Untuned `distilgpt2` baseline (original sampled decoder) | 1.12 | 1.11 |
| 1-epoch prefix (`v=5`, no projection, `lr=1e-2`) + final decoder | 22.40 | 33.02 |
| Final 3-epoch prefix (`v=5`, no projection, `lr=1e-2`) + final decoder | **28.21** | **39.36** |
| Total improvement over untuned baseline | **+27.09** | **+38.25** |

### Learning Rate Sensitivity

Using 5 virtual tokens, no projection, 1 epoch, and the original 50-token sampled beam decoder, standard fine-tuning learning rates (`5e-5`) barely move the randomly initialized prefix embeddings:

| Initial learning rate | Mean train loss | Small BLEU | Dev BLEU |
| :--- | ---: | ---: | ---: |
| `5e-5` | 6.85 | 0.89 | 1.82 |
| `1e-2` | Unrecorded | **8.46** | **11.83** |

Raising the learning rate by $200\times$ to `1e-2` was necessary for the prefix to begin steering `distilgpt2` toward restaurant descriptions.

### Repetition Control and Decoding Ablations

Holding the 1-epoch `lr=1e-2` checkpoint fixed, decoding choices were ablated on a 61-input development subset (5 beams, 50-token cap):

| Decoding setting (61-input dev subset) | Subset BLEU | First-sentence-only BLEU |
| :--- | ---: | ---: |
| Sampled beam search | 13.14 | 18.00 |
| Deterministic beam search | 9.16 | 10.46 |
| Deterministic beam search + trigram blocking (`no_repeat_ngram_size=3`) | 24.77 | 24.22 |
| Trigram blocking + repetition penalty 1.2 | 24.79 | 24.54 |

Switching from sampled to deterministic beam search initially *dropped* BLEU by 3.98 points because the model fell into high-probability repetition loops. Blocking repeated trigrams yielded a **+15.61 BLEU** jump; adding a repetition penalty of 1.2 added only +0.02 and was omitted.

Next, length control and candidate reranking were tested on the same 61-input subset:

| Setting on 61-input dev subset (1-epoch checkpoint) | BLEU | Mean output length (words) |
| :--- | ---: | ---: |
| 5 beams, 50-token cap | 24.77 | 44.3 |
| 5 beams, 50-token cap + sentence-boundary trimming | 26.50 | 25.0 |
| 5 beams, 50-token cap + length penalty 0.5 | 24.77 | 44.3 |
| 5 beams, 40-token cap | 28.19 | 35.6 |
| 5 beams, 35-token cap | 29.19 | 31.3 |
| 5 beams, 30-token cap | 28.76 | 26.7 |
| 5 beams, 25-token cap | 30.63 | 22.4 |
| 10 beams + slot-coverage reranking, 25-token cap | **32.53** | Unrecorded |

Evaluating the length cap and 10-beam reranking on the full 547-input development set (1-epoch checkpoint, 10 beams):

| `max_new_tokens` | Top beam only | Rerank 10 beams | Gain from reranking |
| ---: | ---: | ---: | ---: |
| 20 | 28.98 | 31.53 | +2.55 |
| 25 | **32.87** | **33.04** | +0.17 |
| 30 | 31.23 | 32.00 | +0.77 |

Batching also accelerated inference substantially: in an earlier Apple Silicon MPS benchmark (5 beams), decoding one record at a time took **2.3–2.9 s/record**, whereas `decodebatchsize = 16` reduced latency to **0.64 s/record** with identical outputs on the 61-row verification check. Increasing the batch size to 32 provided no further speedup.

### Training Duration, Prefix Length, and Projection Sweep

All five training configurations below were evaluated on all 547 development inputs with the identical final decoder (10 beams, trigram blocking, 10-beam reranking, 25-token cap):

| Virtual tokens | Projection | Initial LR | Epochs | Training loss by epoch | Dev BLEU |
| ---: | :---: | ---: | ---: | :--- | ---: |
| 5 | Off | `1e-2` | 1 | Unrecorded | 33.02 |
| 5 | Off | `1e-2` | 3 | `1.7169 → 1.4309 → 1.3855` | **39.36** |
| 10 | On | `1e-2` | 3 | `4.7340 → 4.1591 → 3.8848` | 9.64 |
| 20 | On | `1e-2` | 3 | `4.4303 → 3.9968 → 3.6611` | 2.13 |
| 10 | Off | `3e-2` | 3 | `1.5147 → 1.3008 → 1.2460` | 32.27 |

![Development BLEU by prefix-training configuration across 547 E2E inputs](assets/prefix_tuning_controlled_nlg/training_bleu_comparison.png)

On the RTX 4090, each epoch of the selected 3-epoch run took approximately **86 seconds** across 2,096 batches. Extending training from 1 to 3 epochs (which also stretches the linear learning-rate decay schedule) added **+6.34 dev BLEU** (33.02 $\to$ 39.36).

Re-tuning `max_new_tokens` on the 3-epoch checkpoints confirmed that 25 tokens remained optimal for the winning unprojected model:

| `max_new_tokens` | 5 tokens, projection Off, 3 epochs | 10 tokens, projection On, 3 epochs |
| ---: | ---: | ---: |
| 20 | 38.33 | 8.86 |
| 25 | **39.36** | 9.64 |
| 30 | 38.56 | 11.02 |
| 35 | 35.64 | **11.20** |

### Qualitative Examples and Error Modes

Inspecting individual predictions exposes failure modes that corpus-average BLEU conceals:

1. **Missing negation and casing-evading repetition (`small ID 0`)**:
   - *Input*: `name : Alimentum | area : city centre | family friendly : no`
   - *Reference*: `There is a place in the city centre , Alimentum , that is not family - friendly .`
   - *Untuned baseline*: `___________    This is the first of a series of posts about the upcoming release of the new version of Ubuntu 12.04 LTS. ...`
   - *Prefix-tuned*: `Alimentum is located in the city centre near the city center near the City Centre.  It is a place that serves`
   - *Diagnosis*: The model repeats the location using spelling/capitalization variants (`city centre` / `city center` / `City Centre`), which bypasses exact token-level trigram blocking. It also omits `family friendly : no`, producing the exact same output for `small ID 2` where `family friendly : yes`.

2. **Truncation from a hard token cap (`dev ID 79`)**:
   - *Input*: `name : Clowns | Type : coffee shop | food : English | customer rating : 1 out of 5 | area : riverside | near : Clare Hall`
   - *Prefix-tuned*: `Located near Clare Hall in the riverside area, there is a coffee shop called Clowns that serves English food. It is`
   - *Diagnosis*: Five of six attributes are realized cleanly, but the 25-token cap cuts off the sentence mid-clause (`"It is"`) before expressing the rating `1 out of 5`.

3. **High BLEU despite factual hallucination (`dev ID 377`)**:
   - *Input*: `name : The Golden Palace | Type : coffee shop | food : Chinese | price : more than £ 30 | customer rating : high | area : city centre`
   - *Prefix-tuned*: `The Golden Palace serves Chinese food. It is located in the city centre. It has a price range of more than 30 euros`
   - *Diagnosis*: The output changes `£` to `euros` and omits both `coffee shop` and `high` rating, yet still earns **92.3 sentence BLEU** due to strong $n$-gram overlap with the reference.

---

## Takeaways and Failure Modes

- **Training loss does not monotonically track generation quality**: The 10-token unprojected run (`lr=3e-2`) achieved the lowest training loss (`1.2460`) yet scored **32.27 dev BLEU**—7.09 points below the 5-token run (`1.3855` loss, **39.36 dev BLEU**). Checkpoint selection for NLG must be guided by generation metrics and qualitative inspection rather than teacher-forced cross-entropy alone.
- **Prefix-tuning requires aggressive learning rates and careful projection tuning**: At `5e-5`, the frozen backbone's attention is barely perturbed (1.82 dev BLEU). Meanwhile, enabling MLP projection (`prefix_projection=True`) at `lr=1e-2` with 10–20 virtual tokens stalled at high training loss (`3.66–3.88`) and poor BLEU (`2.13–9.64`). Because those runs varied both prefix length and projection simultaneously, isolating whether a smaller learning rate (such as `5e-3`) recovers projected prefixes remains an open ablation.
- **Decoding constraints drive a massive share of small-LM quality**: With a frozen 6-layer `distilgpt2` backbone, deterministic beam search alone suffered severe repetition loops (9.16 BLEU on the 61-input subset). Adding trigram blocking (+15.61 BLEU), a 25-token generation cap (+5.86 BLEU), and slot-coverage reranking (+1.90 BLEU with 10 beams) accounted for most of the early gains before multi-epoch training pushed the score to 39.36.
- **Limits of substring reranking and token caps**: Reranking can only rescue an attribute if at least one beam generates it, and its `slot_vocab` depends on the batch/file being decoded. Handling boolean attributes like `family friendly` requires explicit negation-aware scoring, and replacing a hard 25-token cap with a sentence-complete stopping criterion would prevent mid-clause truncation on attribute-rich records.
