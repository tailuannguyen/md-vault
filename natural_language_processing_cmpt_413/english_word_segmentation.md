---
title: Probabilistic English Word Segmentation with Unigram Language Models
course: CMPT 413/713
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/english-word-segmentation.html"
published_date: 2026-12-05
slug: english-word-segmentation
publish_target: blog
date: 2026-10-22
updated: 2026-12-05
tags:
  - cmpt413
  - nlp/word-segmentation
  - language-models
---

# Probabilistic English Word Segmentation with Unigram Language Models

## Problem and motivation

Word segmentation recovers word boundaries from continuous text that lacks whitespace—for example, mapping `thisisatest` to `this is a test` or `nowthatcherisdead` to `now thatcher is dead`. Although English normally marks word boundaries with spaces, unspaced strings arise in hashtags, domain names, URLs, and noisy OCR or speech transcripts.

Simple dictionary-matching heuristics (such as greedy longest-match) struggle whenever multiple valid parses exist—for instance, `nowthatcherisdead` can be parsed as either `now thatcher is dead` or `now that cher is dead`. A probabilistic language model resolves this ambiguity by scoring candidate segmentations according to how likely their constituent words are in natural English. However, even with a large unigram table, the behavior of a probabilistic segmenter depends critically on how it scores **out-of-vocabulary (OOV)** strings and **numeric tokens**: a flat unknown-word probability causes the solver to leave entire multi-word phrases unsplit, whereas an overly harsh length penalty shreds genuine OOV tokens into fragments.

## Mathematical foundations

### Unigram language model and maximum likelihood estimation

Given a continuous string $s = c_1 c_2 \cdots c_n$, a segmentation partitions $s$ into a sequence of tokens $w_1, w_2, \dots, w_k$ whose concatenation equals $s$. Under a unigram language model (see [[01b_language_models]] and [[language_model_derivations]]), words are assumed to be conditionally independent, so the probability of a candidate sequence is the product of individual word probabilities:

$$
P(w_1, w_2, \dots, w_k) = \prod_{i=1}^{k} P(w_i).
$$

Using word counts from a large corpus (here `count_1w.txt`, derived from the Google 1T n-gram corpus with roughly $333\text{K}$ unique words and $N \approx 5.88 \times 10^{11}$ total token occurrences), the maximum likelihood estimate for any vocabulary word $w \in V$ is:

$$
P(w) = \frac{\operatorname{count}(w)}{N}, \qquad N = \sum_{v \in V} \operatorname{count}(v).
$$

### Dynamic programming formulation

The segmenter seeks the partition of $s$ with maximum unigram probability:

$$
\hat{w}_{1:k} = \arg\max_{w_1 \cdots w_k = s} \prod_{i=1}^{k} P(w_i).
$$

Because unigram probabilities factor multiplicatively across tokens, the objective exhibits optimal substructure: if the best segmentation of $s$ begins with prefix $w_1 = \text{first}$, then the remainder $\text{rem}$ must also be segmented optimally. Denoting the empty string by $\varepsilon$:

$$
\operatorname{segment}(\varepsilon) = []
$$

$$
\operatorname{segment}(s) = \arg\max_{(\text{first}, \text{rem}) \in \operatorname{splits}(s)} P\bigl([\text{first}] + \operatorname{segment}(\text{rem})\bigr).
$$

Restricting the first token length to at most $L = 20$ characters bounds the branching factor at each position to $\min(|s|, L)$. Memoizing $\operatorname{segment}(\cdot)$ ensures that each of the $|s|$ suffixes is solved at most once rather than exploring an exponential number of partitions.

### Unknown-word probability smoothing

For any candidate token $w \notin V$, the model must assign a fallback probability $P_{\text{unknown}}(w) > 0$. Three fallback functions were analyzed and compared:

1. **Constant fallback (baseline, `missingfn=None`)**:

$$
P_{\text{unknown}}(w) = \frac{1}{N}.
$$

   Because this probability is independent of token length $|w|$, keeping an unspaced string of length $\le L$ as a single unknown token yields $1/N \approx 1.70 \times 10^{-12}$. Whenever the product of the true words' probabilities falls below $1/N$, the segmenter refuses to split the string. For example, on `unclimatechangebody` (19 characters):

$$
P(\text{un}) \cdot P(\text{climate}) \cdot P(\text{change}) \cdot P(\text{body}) \approx 2.94 \times 10^{-16} < \frac{1}{N} \approx 1.70 \times 10^{-12},
$$

   so the baseline leaves `unclimatechangebody` completely unsplit. Only very high-frequency phrases (such as `wearethepeople`) have a word-probability product large enough to beat $1/N$.

2. **Base-$N$ exponential penalty (`missingfn`)**:

$$
P_{\text{unknown}}(w) = \frac{1}{N^{|w|}}.
$$

   Penalizing each character by a factor of $N \approx 5.88 \times 10^{11}$ makes long unknown tokens vanishingly unlikely compared to any sequence of real words. This eliminates the unsplit failures of the baseline, at the cost of heavily over-penalizing genuine OOV tokens (such as gibberish strings), which get broken into short accidental dictionary matches.

3. **Norvig's base-10 exponential penalty (`avoid_long_words`)**:

$$
P_{\text{unknown}}(w) = \frac{10}{N \cdot 10^{|w|}} = \frac{1}{N \cdot 10^{|w|-1}}.
$$

   This penalizes each additional character of an unknown word by a factor of $10$ (matching $1/N$ when $|w| = 1$). It is strong enough to prefer splitting into known words over leaving a long phrase unsplit, while keeping a purely unknown token of length $a + b$ intact rather than splitting it into two unknown tokens of lengths $a$ and $b$:

$$
P_{\text{unknown}}(u_a) \cdot P_{\text{unknown}}(u_b) = \frac{10}{N \cdot 10^a} \cdot \frac{10}{N \cdot 10^b} = \frac{10}{N} \cdot \frac{10}{N \cdot 10^{a+b}} \ll P_{\text{unknown}}(u_{a+b}).
$$

   Splitting one unknown string into two unknown strings incurs an extra factor of $10/N \ll 1$, so unsegmented gibberish remains grouped unless high-probability dictionary tokens can be carved out of it.

### Evaluation metric

Segmentation quality is evaluated with a per-sentence token-multiset $F_1$ score (`ensegment_check.py`). For each reference sentence $r$ and predicted sentence $\hat{r}$, token counts are compared via $\Delta(w) = C_{\hat{r}}(w) - C_r(w)$ across all unique word types appearing in either sentence:

- Each word type with $\Delta(w) = 0$ adds $1$ to $\text{TP}$ (exact count match).
- Each word type with $\Delta(w) > 0$ adds $1$ to $\text{FP}$ (over-predicted type).
- Each word type with $\Delta(w) < 0$ adds $1$ to $\text{FN}$ (under-predicted or missed type).

Summing $\text{TP}$, $\text{FP}$, and $\text{FN}$ across the dataset yields:

$$
\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad
\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad
F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.
$$

## Implementation details

The implementation follows Peter Norvig's recursive unigram segmenter architecture from *Beautiful Data*, extended with custom unknown-word probability functions and numeric-span handling in `ensegment.py`.

### Probability table (`Pdist`)

`Pdist` subclasses `dict` to map each unigram string to its corpus count, caches the total count $N$, and dispatches unseen keys to a configurable `missingfn`:

```python
class Pdist(dict):
    "A probability distribution estimated from counts in datafile."
    def __init__(self, data=[], N=None, missingfn=None):
        for key, count in data:
            self[key] = self.get(key, 0) + int(count)
        self.N = float(N or sum(self.values()))
        self.missingfn = missingfn or (lambda k, N: 1. / N)

    def __call__(self, key):
        if key in self:
            return self[key] / self.N
        else:
            return self.missingfn(key, self.N)
```

The two length-penalized fallback functions are defined alongside `Pdist`:

```python
def missingfn(key, N):
    "Default missing function for probability distribution."
    return 1. / (N**len(key))

def avoid_long_words(word, N):
    "P. Norvig's function to estimate the probability of an unknown word"
    return 10. / (N * 10**len(word))
```

### Memoized search and numeric-token grouping

`Segment.segment` is wrapped with a dictionary-backed `@memo` decorator and calls `splits_without_numbers` to generate `(first, rem)` candidates. Whenever the current suffix begins with digits, `splits_without_numbers` consumes the entire leading digit sequence as a single token instead of enumerating all prefix lengths up to $L = 20$:

```python
class Segment:
    def __init__(self, Pw):
        self.Pw = Pw

    @memo
    def segment(self, text):
        "Return a list of words that is the best segmentation of text."
        if not text:
            return []
        candidates = (
            [first] + self.segment(rem)
            for first, rem in self.splits_without_numbers(text)
        )
        return max(candidates, key=self.Pwords)

    def splits_without_numbers(self, text, L=20):
        "Return a list of all possible (first, rem) pairs, len(first)<=L."
        num_str = re.match(r'\d+', text)
        if num_str:
            first = num_str.group(0)
            return [(first, text[len(first):])]
        return [(text[:i+1], text[i+1:])
                for i in range(min(len(text), L))]

    def Pwords(self, words):
        "The Naive Bayes probability of a sequence of words."
        return product(self.Pw(w) for w in words)
```

Grouping leading digits via `re.match(r'\d+', text)` serves two purposes:
1. It prevents long multi-digit numbers (such as `12093812093`) from being broken apart when `missingfn` ($1/N^{|w|}$) is active.
2. Once preceding alphabetic tokens are peeled off, any embedded digit span is cleanly isolated as its own token rather than merged with adjacent letters (for example, `top3favouritecomics` splits cleanly into `top 3 favourite comics`).

The CLI entry point sets `sys.setrecursionlimit(10**6)` to support long inputs and instantiates the final configuration with `Pw = Pdist(data=datafile(opts.counts1w), missingfn=missingfn)` and `splits_without_numbers`.

## Experimental results

### Quantitative F1 scores

Experiments were evaluated on the 30-line development set (`dev.txt`) and the held-out test set (`test.txt`):

| Configuration | Unknown-word model | `dev` $F_1$ | `test` $F_1$ |
| :--- | :--- | :---: | :---: |
| Default baseline (`default.py`) | $1 / N$ | `0.8153` | — |
| `avoid_long_words` | $10 / (N \cdot 10^{\lvert w \rvert})$ | `1.0000` | — |
| **Final (`missingfn` + `splits_without_numbers`)** | $1 / N^{\lvert w \rvert}$ | **`1.0000`** | **`0.97`** |

Both length-penalized fallbacks solve every failure case on the development set (`0.8153` $\to$ `1.0000`). The final system uses `missingfn` together with `splits_without_numbers`, which achieved `0.97` $F_1$ on the test set (outperforming `avoid_long_words` on test data).

### Qualitative comparison on development cases

The table below highlights the development-set strings where the constant-fallback baseline (`1/N`, standard `splits`) fails and both length-penalized methods recover the reference segmentation:

| Input | Reference | Baseline (`1/N`) | `missingfn` (`1/N^len(w)`) | `avoid_long_words` |
| :--- | :--- | :--- | :--- | :--- |
| `unclimatechangebody` | `un climate change body` | `unclimatechangebody` (unsplit) | `un climate change body` | `un climate change body` |
| `mentionyourfaves` | `mention your faves` | `mentionyourfaves` (unsplit) | `mention your faves` | `mention your faves` |
| `30secondstoearth` | `30 seconds to earth` | unsplit under `default.py`\* | `30 seconds to earth` | `30 seconds to earth` |
| `currentratesoughttogodown` | `current rate sought to go down` | `current ratesoughttogodown` (partial) | `current rate sought to go down` | `current rate sought to go down` |
| `nowthatcherisdead` | `now thatcher is dead` | `nowthatcherisdead` (unsplit) | `now thatcher is dead` | `now thatcher is dead` |

\*Under `splits_without_numbers`, the leading `30` is isolated even with `missingfn=None`, which allows `30secondstoearth` to segment into `30 seconds to earth`; under the unmodified `default.py` baseline (`splits` + `1/N`), it remains unsplit.

On the ambiguous hashtag `nowthatcherisdead`, both length-penalized models correctly select `now thatcher is dead` over `now that cher is dead` because $P(\text{thatcher}) > P(\text{that}) \cdot P(\text{cher})$.

### Stress tests: gibberish, numbers, and mixed alphanumeric strings

Running the three unknown-word models on `extra_test.txt` and `test.txt` exposes the trade-off between base-$10$ and base-$N$ penalties:

| Input | Baseline (`1/N`, with `splits_without_numbers`) | `missingfn` (`1/N^len(w)` + `splits_without_numbers`) | `avoid_long_words` (`10 / (N * 10^len(w))`) |
| :--- | :--- | :--- | :--- |
| `thistestaddunknownwordtothetest` | `this testaddunknownwordto the test` | `this test add unknown word to the test` | `this test add unknown word to the test` |
| `xzcvxzvdsjkfsadjkfhaewf` | `xzcvxzvdsjkfsadjkfha ewf` | `xz cvx z vds jkf sad jk fha ewf` | `xzcvxzvdsjkfsadjkfha ewf` |
| `sadfsadfapsijfoasi` | `sadfsadfapsijfoasi` | `sad fsa dfa psi jfo as i` | `sadfsadfapsijfoasi` |
| `12093812093` | `12093812093` | `12093812093` | `12093812093` |
| `123213lkdfjgds` | `123213 lkdfjgds` | `123213 lk dfj gds` | `123213 lk dfj gds` |
| `top3favouritecomics` | `top3favouritecomics` | `top 3 favourite comics` | `to p3 favourite comics` |

On `test.txt`, `avoid_long_words` (running with the same `Segment` class and `splits_without_numbers`) also produces several instructive errors driven by gentle OOV penalties on mixed alphanumeric tokens and unigram independence:
- `top3favouritecomics` $\to$ `to p3 favourite comics`: both `p3` and `3` are out-of-vocabulary. Under `avoid_long_words`, the 2-character OOV token `p3` incurs only a $10\times$ penalty relative to `3` ($1/(10N)$ vs. $1/N$), so because $P(\text{to}) > 10 \cdot P(\text{top})$, the split `to p3` outscores `top 3` (and `splits_without_numbers` only triggers when a suffix starts with digits, so it does not prevent proposing `first = "to"`). Under `missingfn`, `p3` incurs $1/N^2 \ll 1/N$, which strongly favors splitting at the digit boundary (`top 3`).
- `worstbossin5words` $\to$ `worst bossin5 words` (leaves `bossin5` fused under the gentler base-$10$ penalty).
- `...to sitdown on...` and `...small un regarded yellow sun` (compound/prefix splits determined solely by unigram frequency ratios without bigram context).

## Takeaways and failure modes

- **Penalty base controls the split-vs.-preserve trade-off**: A constant fallback ($1/N$, base $1$) is too lenient and leaves multi-word phrases unsplit. Norvig's base-$10$ penalty ($10 / (N \cdot 10^{|w|})$) is a well-balanced general-purpose heuristic that splits real English phrases while keeping long OOV gibberish intact. A base-$N$ penalty ($1 / N^{|w|}$) over-penalizes OOV strings—shredding gibberish into short accidental dictionary tokens—yet when paired with `splits_without_numbers`, it achieved the strongest test-set $F_1$ (`0.97`) on real English and alphanumeric inputs.
- **Interaction between OOV penalty strength and numeric-span grouping**: Pairing `missingfn` ($1/N^{|w|}$) with `splits_without_numbers` (`r'\d+'`) combines two complementary mechanisms: the steep base-$N$ penalty prevents mixed alphanumeric OOV tokens like `p3` or `bossin5` from surviving unsplit (whereas base-$10$ lets `to p3` beat `top 3` whenever $P(\text{to}) > 10 \cdot P(\text{top})$), while `splits_without_numbers` prevents leading multi-digit runs such as `12093812093` from being fragmented under `missingfn`.
- **Unigram independence and floating-point underflow**: A unigram model ignores word order and local collocations, causing occasional compound/prefix errors (`sitdown`, `un regarded`, `alot`) that a bigram or neural language model would resolve. In addition, multiplying raw probabilities in `Pwords` works for short phrases and single sentences, but on very long documents it risks floating-point underflow to `0.0`; summing log-probabilities ($\sum_i \log P(w_i)$) is mathematically equivalent and numerically stable at arbitrary length.
