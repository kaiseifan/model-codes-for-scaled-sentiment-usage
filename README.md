# AI companions and mental health on Reddit: classification notebooks

> How can machine learning models be utilized to predict if an AI Companion related post involves mental health and then classify the sentiment? What are the mechanisms behind these models and how accurate can these predictions get?

Six Google Colab notebooks from a two-stage text classification project on Reddit posts about AI companions.

- **Stage 1** (binary): AI companion only vs. AI companion + mental health. 3,932 labelled posts (3,118 / 814).
- **Stage 2** (three classes): attitude toward the AI companion within the 814 mental-health posts. Negative 329, Mixed 255, Positive 230.

## Notebooks

The summaries are the author's working notes, written while the notebooks were being developed.

| File | Original Colab title | Summary |
|---|---|---|
| `notebooks/01_distilbert.ipynb` | (1) DistilBERT | Regular distillbert model, not specifically trained on any reddit data, produced suboptimal results, solely for classifying AIC vs AIC + MH. |
| `notebooks/02_mentalbert_cardiff_sentiment.ipynb` | (2) MentalBERT + First Trial Sentiment Analysis w/Cardiff | MentalBERT implemented with adjusted weights to regularize and prevent overfitting, performed better than distillbert which makes sense as it was trained on reddit data. Second part is a twitter trained sentiment model which produced suboptimal results as it didn't account for the nuance on sentiment toward AI not just sentiment in general. |
| `notebooks/03_mentalbert_nli.ipynb` | (3) MentalBERT + NLI Sentiment Analysis | Same Mentalbert implemented, for the second part of sentiment analysis implemented a Natural Language Inferencing model which is supposed to classify based on hypotheses but this did not work well and was ineffective. |
| `notebooks/04_mentalbert_embeddings_clustering.ipynb` | (4) MentalBERT + Cluster Embeddings + Hybrid Sentiment Approach | Same Mentalbert, implemented clustering and embeddings for the sentiment containing mental health posts to try to distinguish and get a model to predict them. When clustering all, everything was jumbled—the graphic became more clear when I removed mixed, leading me to do research about the ambiguities of mixed sentiment. Also, different models used to see what would be optimal from jhartman emotion classifier–did not function that well. |
| `notebooks/05_two_stage_sentence_conflict.ipynb` | (5) Multifocal Approach w/Stage 1 and Stage 2 Sentence Breaking Sentiment and Using Embeddings | Most effective approach: Same Mentalbert for stage 1. For stage 2, embeddings were used to then train logistic regression with a twitter based model–took sentiment by sentence leading to better overall grasp of text. |
| `notebooks/06_llm_annotator_projection_analysis.ipynb` | (6) LLM, More Graphics, and Projection Analysis | Same code just added a couple blocks to identify moments when the model is confident the sentiment is one thing but it’s something else—try to see if it’s a structural problem or just the model’s fault. Update: Includes an LLM testing now. |

## Data

The dataset (`cleaned_final_data.csv`) is not included, because it contains the text of Reddit posts. The notebooks expect a CSV with at least these columns:

| Column | Values |
|---|---|
| `text` | post text |
| `FINAL LABEL` | `AI Companion only`, `AI Companion + Mental Health` |
| `FINAL ATTITUDE` | `Negative`, `Mixed`, `Positive` (used for the mental-health posts) |

## Running

- Written for Google Colab with a T4 GPU (Python 3.12, June–July 2026). Notebook 6 loads `Qwen/Qwen2.5-7B-Instruct` in 4-bit and was run on a high-RAM runtime.
- Upload the CSV to `/content/cleaned_final_data.csv`.
- Notebooks 2–6 log in to Hugging Face before loading `mental/mental-bert-base-uncased`. Store a token with access to that model in Colab Secrets as `HF_TOKEN`.
- Packages are listed in `requirements.txt`. Versions are not pinned; the notebooks used whatever Colab shipped at the time.

Models downloaded from Hugging Face: `distilbert-base-uncased`, `mental/mental-bert-base-uncased`, `cardiffnlp/twitter-roberta-base-sentiment-latest`, `MoritzLaurer/deberta-v3-large-zeroshot-v2.0`, `sentence-transformers/all-mpnet-base-v2`, `j-hartmann/emotion-english-distilroberta-base`, `Qwen/Qwen2.5-7B-Instruct`.

## Known limitations

These apply to the code and saved outputs as released.

- **One split, no validation set.** Each stage uses a single stratified 80/20 split (`random_state=42`). There is no separate validation set and no cross-validation, and the split is not grouped by author or thread.
- **Checkpoints are selected on the test split.** Every fine-tuning run (Stage 1 in all six notebooks, and the Stage 2 fine-tune in notebook 2) passes the test split as `eval_dataset` with `load_best_model_at_end=True`. The checkpoint, and early stopping where it is used, are therefore chosen on the test split, and the test scores from these runs are optimistic. The "validation" curves in the training-dynamics figures of notebooks 1 and 2 are test-split curves.
- **Thresholds are tuned on the test split.** The decision-threshold sweep in notebooks 2, 3 and 4 is run on the test split.
- **Stage 2 variants are compared on the same test split.** The feature sets tried in notebooks 4–6 were all scored on the one test split, and the best was chosen from those scores.
- **The projection analysis includes training posts.** In the last cell of notebook 6 the polarity axis is built from training-split centroids, but the histograms and Bhattacharyya coefficients are computed over all 814 posts, including the training posts that define the centroids.
- **The LLM comparison is one model and one prompt.** Notebook 6 compares a single quantized model with a single prompt against the human labels on all 814 posts.
- **These are working notebooks.** Some cells show output from earlier runs, and not every notebook runs cleanly from top to bottom as saved.

## Changes made for release

- Outputs that printed Reddit post text were removed from three cells of notebook 6. The index, label and score lines of those outputs were kept.
- Colab widget state, progress-bar outputs, file-download outputs and per-cell execution metadata were removed.
- One line of prose typed into a code cell in notebook 3 was changed to a markdown cell.
- The code is otherwise unchanged.

## License

MIT. See `LICENSE`.
