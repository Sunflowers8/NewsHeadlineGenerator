# News Headline Generation using Seq2Seq Encoder-Decoder

An abstractive text summarization project that reads a full BBC news article and automatically generates a concise headline using two Encoder-Decoder architectures: **Seq2Seq LSTM** (no attention) vs **Seq2Seq + Attention**.

> **Course:** TECH 405 – Artificial Neural Network & Deep Learning  
> **Institution:** Presidential Graduate School  
> **Author:** Simran Thapa | **Platform:** Google Colab (GPU: T4)

---

## Problem Statement

Given the body of a news article, generate a short, accurate headline — an **abstractive summarization** task where the model must understand and rephrase, not just extract.

---

## Dataset

**BBC News Summary Dataset**

| Property | Value |
|---|---|
| Source | Kaggle / D. Greene & P. Cunningham (2006) |
| Total articles | 2,225 |
| Categories | Business, Entertainment, Politics, Sport, Tech |
| Target | First sentence of each human-written summary |
| Link | https://www.kaggle.com/datasets/pariza/bbc-news-summary |

---

## Models

### Model 1 — Seq2Seq Encoder-Decoder (No Attention)
```
Encoder:
  Embedding(20000, 128) → Dropout(0.3)
  → LSTM(256, return_state=True)
  → [state_h, state_c]  ← Context Vector

Decoder:
  Embedding(20000, 128) → Dropout(0.3)
  → LSTM(256, initial_state=context_vector)
  → Dense(20000, softmax)
```

### Model 2 — Seq2Seq + Attention
```
Encoder:
  Embedding → LSTM(256, return_sequences=True, return_state=True)
  → all_hidden_states + [state_h, state_c]

Decoder:
  Embedding → LSTM(256, initial_state=context)
  → Attention([dec_out, enc_all_states])  ← dynamic focus
  → Concatenate([dec_out, attn_context])
  → Dense(20000, softmax)
```

---

## Pipeline

```
BBC Articles + Summaries
        ↓
  Extract 1st summary sentence as headline
        ↓
  Clean → wrap with <sos> / <eos>
        ↓
  Shared Tokenizer (articles + headlines)
        ↓
  Pad: encoder=100 tokens, decoder=12 tokens
        ↓
  Seq2Seq LSTM ──┐
                 ├── ROUGE-1 / ROUGE-2 / ROUGE-L Evaluation
  Seq2Seq+Attn ──┘
        ↓
  Greedy Decoding → Generate headlines for custom articles
```

---

## Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `VOCAB_SIZE` | 20,000 | Shared vocabulary |
| `MAX_ARTICLE_LEN` | 100 | Encoder input tokens |
| `MAX_HEADLINE_LEN` | 12 | Decoder output tokens |
| `EMBED_DIM` | 128 | Word embedding size |
| `LATENT_DIM` | 256 | LSTM hidden state / context vector size |
| `BATCH_SIZE` | 64 | |
| `EPOCHS` | 30 | With EarlyStopping (patience=5) |

---

## Evaluation Metric: ROUGE

| Metric | What it measures |
|---|---|
| ROUGE-1 | Unigram (word-level) overlap with reference headline |
| ROUGE-2 | Bigram (phrase-level) overlap |
| ROUGE-L | Longest common subsequence — structural similarity |

### Expected Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Seq2Seq (no Attention) | ~0.30–0.34 | ~0.10–0.15 | ~0.28–0.32 |
| Seq2Seq + Attention | ~0.37–0.42 | ~0.16–0.22 | ~0.34–0.40 |

Attention outperforms vanilla Seq2Seq because it lets the decoder focus on the most newsworthy sentence at each generation step, rather than relying on a single compressed 256-dimensional context vector.

---

## Project Structure

```
Seq2Seq-News-Headline-Generator/
│
├── NewsHeadlineGenerator.ipynb   # Main Colab notebook
├── README.md
│
└── outputs/
    ├── eda_word_lengths.png       # Article vs headline length distribution
    ├── training_history.png       # Loss & accuracy curves (both models)
    └── rouge_comparison.png       # ROUGE bar chart: Seq2Seq vs Attention
```

---

## Getting Started (Google Colab)

1. Open `NewsHeadlineGenerator.ipynb` in Google Colab
2. Set runtime: **Runtime → Change runtime type → T4 GPU**
3. Upload `kaggle.json` for dataset download (or use the built-in demo dataset in Cell 3 — runs with no setup)
4. Run all cells top to bottom

---

## Key Concepts

- **Teacher Forcing:** During training, actual target words are fed as decoder input (not predictions), stabilizing gradient flow
- **Greedy Decoding:** At inference, the highest-probability word is selected at each step and fed back as the next input
- **SOS / EOS Tokens:** `<sos>` initiates decoder generation; `<eos>` signals the model to stop producing words

---

## References

- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS 2014*.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR 2015*. https://arxiv.org/abs/1409.0473
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, *9*(8), 1735–1780.
- Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. *ACL Workshop on Text Summarization*.

---

## License

Academic coursework — TECH 405, Presidential Graduate School. For educational use only.
