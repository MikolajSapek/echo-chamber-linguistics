# Echo Chamber Linguistics — Predicting Political Ideology from YouTube Comments

Can the lexical content of a single YouTube comment predict the political ideology of the channel it was posted on? A binary classification study (left vs right) on **301,536 English YouTube comments** scraped from 7 US political channels, comparing five models from sparse linear baselines to a fine-tuned transformer and a frontier LLM.

> CBS Natural Language Processing final project (CDSCO1002E), 2026.
> Authors: Mikołaj Sapek, Julia Nowak, Yasemin Pagano, Peter Emil Larsen Have.

📄 Part of my portfolio: [mikolajpawelsapek.eu](https://mikolajpawelsapek.eu/Projects/nlp-echo-chamber.html)
🤗 Dataset: [Sapek007/yt-political-comments](https://huggingface.co/datasets/Sapek007/yt-political-comments)

---

## Research question

> Can the lexical content of a YouTube comment alone predict the political ideology of the channel it was posted on?

## Models & results

After an 80/20 stratified split (seed 42):

| # | Model | Representation | F1 macro |
|---|---|---|---:|
| 1 | Complement Naïve Bayes | Bag of Words | ≈ 0.69 |
| 2 | LinearSVC | TF-IDF (word + char n-grams) | 0.718 |
| 3 | Logistic Regression | Word2Vec embeddings | ≈ 0.66 |
| 4 | **DistilBERT (fine-tuned)** | Contextual transformer | **0.726** |
| 5 | GPT-4o-mini (zero/few-shot) | Frontier LLM | ≈ 0.555 |

![Model comparison](figures/model_comparison.png)

## Key findings

1. **The task is lexical, not compositional.** Fine-tuned DistilBERT (0.726) barely edges out a TF-IDF LinearSVC baseline (0.718): polarised commenters use a small high-signal vocabulary (Trump, MAGA, Biden, woke) that n-gram features capture directly, so contextual embeddings add little.
2. **Cross-channel generalisation drops 12.6 points** (0.718 → 0.592) when holding out a whole channel — the model partially learns channel writing style (length, punctuation, register), not pure ideology.
3. **GPT-4o-mini zero-shot ≈ chance (~0.56):** without supervision it refuses to commit or hallucinates centrist answers, because the task requires aligning with *channel positioning* rather than the comment's own ideology.

### Top features learned by LinearSVC
![Top features](figures/lr_top_features.png)

### Cross-channel generalisation ablation
![Cross-channel ablation](figures/cross_channel_generalisation.png)

### DistilBERT training & confusion matrix
| Training loss | Confusion matrix |
|---|---|
| ![DistilBERT loss](figures/distilbert_loss.png) | ![DistilBERT CM](figures/cm_distilbert.png) |

## Method & stack

- **Data:** 301,536 comments from 7 US political channels; two cleaning variants (`text_clean`, `text_clean_baseline`); 80/20 stratified split.
- **Classical NLP:** Bag of Words, TF-IDF (word + char n-grams), Word2Vec embeddings.
- **Deep learning:** fine-tuned DistilBERT (Hugging Face Transformers).
- **LLM baseline:** GPT-4o-mini zero- and few-shot prompting.
- **Analysis:** cross-channel hold-one-out ablation, LDA topic modelling, confusion matrices, top-feature inspection.
- **Stack:** Python, scikit-learn, Gensim, Hugging Face Transformers, PyTorch, Matplotlib; Google Colab.

## Limitations

1. **Channel-label proxy** — every commenter inherits the host channel's ideology, so cross-ideological commenters get mislabelled.
2. **No cross-channel generalisation** — F1 drops from 0.718 to 0.592 on unseen channels.
3. **DistilBERT best-epoch selection used test F1**, giving a minor optimistic bias; a clean train/val/test split would give a lower but cleaner estimate.

## Repository contents

- `echo_chamber_linguistics.ipynb` — full executable notebook (scraping pipeline notes, cleaning, all five models, ablations)
- `paper.pdf` — final paper
- `figures/` — all figures

## AI disclosure

Coding assistance via Claude/ChatGPT (boilerplate scaffolding, debugging, documentation). All modelling decisions, preprocessing logic, label engineering and analytical narrative are the authors'.

## License

Code released under the MIT License.
