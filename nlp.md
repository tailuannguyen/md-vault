# Natural language processing

CMPT 413/713

## Course overview

Natural language processing examines the theoretical and applied problems of building systems that extract and represent meaning from sentences and whole discourses. It draws on linguistics, cognitive psychology, artificial intelligence, and computing science.

Human languages differ from programming languages: their structure and meaning are harder to encode explicitly, and systems must learn from observations while handling ambiguity. NLP uses computer algorithms to analyze languages such as English, Korean, and thousands of others.

Applications include translating speech between languages during a phone call, animating a person speaking written text, interpreting instructions for a robot, discovering protein–drug interactions in medical abstracts, and analyzing ancient scripts. These applications connect language understanding and representation to practical tasks.

The material introduces basic linguistic concepts and algorithms for processing text with probabilistic models and neural networks. Probability, linear algebra, and calculus provide the mathematical foundations; Python and PyTorch support implementing and training these models.

## Course topics

- Language models.
- Word representations.
- Supervised machine learning for NLP.
- Neural models for NLP.
- Sequence labeling.
- Machine translation.
- Semantics.
- NLP applications.

## Educational goals

- Understand the algorithms and techniques used in NLP, including how computers represent words and model text as sequences.
- Understand the mathematics and training of common models, including language models, recurrent neural networks, and transformers.
- Understand basic NLP tasks such as part-of-speech tagging and how models support applications such as machine translation.

## Note outline

- [01: NLP introduction](natural_language_processing_cmpt_413/01_nlp_introduction.md): language, NLP applications, and representation, composition, and prediction.
- [01a: NLP history and representations](natural_language_processing_cmpt_413/01a_history_and_representations.md): rules and learned representations, scale and sparsity, the Vauquois triangle, context learning, and composition.
- [01b: Language models](natural_language_processing_cmpt_413/01b_language_models.md): sequence probabilities, vocabulary handling, n-grams, smoothing and interpolation, generation, evaluation, and perplexity.
- [Language model derivations](natural_language_processing_cmpt_413/language_model_derivations.md): the companion to note 01b, with maximum-likelihood estimation proofs and normalization over variable-length strings using STOP.
- [02: Text classification and Naive Bayes](natural_language_processing_cmpt_413/02_text_classification.md): document models, Naive Bayes, event models, data splits, and classification metrics.
- [03: Logistic regression](natural_language_processing_cmpt_413/03_logistic_regression.md): binary and multiclass probabilities, loss gradients, regularization, and learned features.
- [Logistic regression derivations](natural_language_processing_cmpt_413/logistic_regression_derivations.md): the companion to note 03, with log odds, likelihood and cross-entropy, chain-rule gradients, and L1 sparsity.
- [04: Neural networks](natural_language_processing_cmpt_413/04_neural_networks.md): layers, activations, backpropagation, optimization, and generalization.
- [Neural network training derivations](natural_language_processing_cmpt_413/neural_network_training_derivations.md): the companion to note 04, with nonlinearity and XOR, computational graphs, worked backpropagation, and loss gradients.
- [05: Word vectors](natural_language_processing_cmpt_413/05_word_vectors.md): word representations, cosine similarity, co-occurrence counts, weighting, SVD, and neural models for text.
- [06: Word2vec](natural_language_processing_cmpt_413/06_word2vec.md): skip-gram, negative sampling, CBOW, GloVe, FastText, embedding evaluation, and sentence representations.
- [Word2vec training derivations](natural_language_processing_cmpt_413/word2vec_training_derivations.md): the companion to note 06, with full-softmax gradients, negative-sampling gradients, and the shifted-PMI derivation.

## Assignments and projects

- [Probabilistic English word segmentation with unigram language models](natural_language_processing_cmpt_413/english_word_segmentation.md): memoized dynamic-programming word segmentation comparing unknown-word length penalties (`1/N`, `avoid_long_words`, and `1/N^|w|`) and atomic numeric-token splitting (dev F1 0.8153 → 1.0000; test F1 0.97).
- [Contextual spell checking with DistilBERT and a noisy-channel candidate model](natural_language_processing_cmpt_413/contextual_spell_checking_bert.md): two-stage candidate generation and batched multi-mask DistilBERT contextual reranking with contraction handling and edit-distance penalties (dev accuracy 0.23 → 0.828; 6.4× batched runtime speedup).
- [Robust phrasal chunking with frozen and fine-tuned DistilBERT, CRFs, typo augmentation, and ensembling](natural_language_processing_cmpt_413/robust_phrasal_chunking_frozen_distilbert.md): CoNLL-2000 noisy phrasal chunking across frozen DistilBERT + POS/CRF (61.45 → 94.81 FB1) and fine-tuned DistilBERT + CRF + typo-noise sweeps + emission-cached 4-model ensembling (90.67 → 96.44 dev FB1).
- [Attention-based neural machine translation and beam search decoding](natural_language_processing_cmpt_413/neural_machine_translation_attention.md): Bahdanau additive attention, GNMT length-normalized beam search (`beam_size=3..8`), and attention-based `<unk>` copying on German-to-English seq2seq translation (1.86 → 16.10 dev BLEU; 20.47–20.49 test BLEU).
- [Prefix-tuning for controlled table-to-text generation](natural_language_processing_cmpt_413/prefix_tuning_controlled_nlg.md): parameter-efficient prefix-tuning of frozen `distilgpt2` (46,080 trainable parameters, ~0.056%) with beam search, trigram blocking, and slot-coverage reranking (1.11 → 39.36 dev BLEU).
- [Traceable question answering over SEC 10-K filings: structure-aware retrieval, verbatim citations, and abstention](natural_language_processing_cmpt_413/traceable_sec_10k_qa.md): non-generative financial QA combining single-parse inline-XBRL SQLite indexing, structure-aware chunking, BM25 + 200D LSA RRF retrieval with one-hop note following, verbatim extraction, and selective abstention (75.0% answer accuracy, 78.6% citation accuracy, 89.3% recall@5 on Microsoft FY2025 10-K).
