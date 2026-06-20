# Echo Chamber Linguistics — Predicting Political Ideology from YouTube Comments

![Can YouTube comment text predict political channel ideology?](figures/title.png)

Can the lexical content of a single YouTube comment predict the political ideology of the channel it was posted on? A binary classification study (left vs right) on **301,536 English YouTube comments** scraped from 7 US political channels, comparing five models from sparse linear baselines to a fine-tuned transformer and a frontier LLM.

> CBS Natural Language Processing and Text Analytics final project (CDSCO1002E), 2026 · Group Fri-174161-2.
> Authors: Mikołaj Sapek, Julia Nowak, Yasemin Pagano, Peter Emil Larsen Have.

📄 Portfolio write-up: [mikolajpawelsapek.eu](https://mikolajpawelsapek.eu/Projects/nlp-echo-chamber.html)
🤗 Dataset: [Sapek007/yt-political-comments](https://huggingface.co/datasets/Sapek007/yt-political-comments)

---

## Research question

> Can the lexical content of a YouTube comment alone predict the political ideology of the channel it was posted on?

A deliberately hard framing: the label is the **channel's** ideology, not the commenter's, so the model must find signal in individual comments that may or may not align with the host's stance.

## Pipeline

| Stage | Method | Output |
|---|---|---|
| Cleaning 1 | Row filtering | 301,536 rows |
| Cleaning 2 | Two text variants (`text_clean`, `text_clean_baseline`) | model-specific inputs |
| Split | 80/20 stratified, seed 42 | train / test |
| Model 1 | Complement Naïve Bayes + Bag of Words | F1 ≈ 0.69 |
| Model 2 | LinearSVC + TF-IDF (word + char n-grams) | **F1 0.718** |
| Model 3 | Word2Vec + Logistic Regression | F1 ≈ 0.66 |
| Model 4 | DistilBERT fine-tuned | **F1 0.726** |
| Model 5 | GPT-4o-mini zero/few-shot | F1 ≈ 0.555 |
| Ablation | Hold out one channel at a time | **−12.6 pts** |

## Results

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
2. **Cross-channel generalisation drops 12.6 points** (0.718 → 0.592) when holding out a whole channel — the model partially learns channel writing *style* (length, punctuation, register), not pure ideology. Removing host/brand tokens recovers nothing; the residual style signal is irreducible without explicit style normalisation.
3. **GPT-4o-mini zero-shot ≈ chance (~0.56):** without supervision it refuses to commit or hallucinates centrist answers, because the task requires aligning with *channel positioning* rather than the comment's own ideology.

## Figures

### Exploratory data analysis
![EDA overview](figures/eda_overview.png)

### Top words per ideology
![Top words](figures/top_words_per_ideology.png)

### Top features learned by LinearSVC
![Top features](figures/lr_top_features.png)

### Cross-channel generalisation ablation
![Cross-channel ablation](figures/cross_channel_generalisation.png)

### DistilBERT training & confusion matrix
| Training loss | Confusion matrix |
|---|---|
| ![DistilBERT loss](figures/distilbert_loss.png) | ![DistilBERT CM](figures/cm_distilbert.png) |

### Baseline confusion matrices
| Naïve Bayes | LinearSVC + TF-IDF | Word2Vec + LR |
|---|---|---|
| ![NB](figures/cm_naive_bayes.png) | ![SVC](figures/cm_lr_tfidf.png) | ![W2V](figures/cm_word2vec.png) |

### LDA topic modelling (qualitative bonus)
![LDA topics](figures/nlp_final_notebook_29_1.png)

## Method & stack

- **Data:** 301,536 comments from 7 US political channels; two cleaning variants; 80/20 stratified split (seed 42).
- **Classical NLP:** Bag of Words, TF-IDF (word + character n-grams), Word2Vec embeddings.
- **Deep learning:** fine-tuned DistilBERT (Hugging Face Transformers, PyTorch).
- **LLM baseline:** GPT-4o-mini zero- and few-shot prompting.
- **Analysis:** cross-channel hold-one-out ablation, LDA topic modelling, confusion matrices, top-feature inspection.
- **Stack:** Python, scikit-learn, Gensim, Hugging Face Transformers, PyTorch, Matplotlib; Google Colab.

## Oral defence — likely questions

- **Why channel labels instead of commenter ideology?** Per-commenter labelling is infeasible at this scale, and the channel signal is strong enough to make the binary problem learnable. The ceiling is acknowledged in Limitations.
- **Why is DistilBERT only ~0.01 F1 above TF-IDF?** The task is lexical, not compositional — n-gram features already capture the small high-signal vocabulary, so contextual embeddings add little.
- **Why does cross-channel performance drop 12.6 points?** The model partially learns channel writing style; the residual style signal is irreducible without explicit normalisation.
- **Why is GPT-4o-mini so weak?** It won't commit to a label or hallucinates centrist responses; the task needs alignment with *channel positioning*, which a generalist LLM has no incentive to do unsupervised.

## Limitations

1. **Channel-label proxy** — every commenter inherits the host channel's ideology, so cross-ideological commenters get mislabelled.
2. **No cross-channel generalisation** — F1 drops from 0.718 to 0.592 on unseen channels.
3. **DistilBERT best-epoch selection used test F1**, giving a minor optimistic bias; a clean train/val/test split would give a lower but cleaner estimate.

## AI disclosure

Coding assistance via Claude/ChatGPT (boilerplate scaffolding, debugging, documentation). All modelling decisions, preprocessing logic, label engineering and analytical narrative are the authors'.

## Repository contents

- `echo_chamber_linguistics.ipynb` — full executable notebook (cleaning, all five models, ablations, LDA)
- `paper.pdf` — final paper
- `figures/` — all figures

## License

Code released under the MIT License.
