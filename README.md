# StoryMaker AI — Children’s Story Generator (NMF + LSTM, Genre-Conditioned)

An end-to-end pipeline that starts from story PDFs, extracts and cleans text, discovers themes/“genres” via topic modeling (TF-IDF + NMF), labels the corpus with genre tags, trains an LSTM language model, and generates **new stories conditioned on genre** using **Top-P (nucleus) sampling** plus **keyword boosting**.

---

## Table of Contents
- [Features](#features)
- [Architecture (Pipeline Flow)](#architecture-pipeline-flow)
- [Project Structure](#project-structure)
- [Data Format (Tags)](#data-format-tags)
- [Requirements & Installation](#requirements--installation)
- [Quickstart (Full Pipeline)](#quickstart-full-pipeline)
- [Technical Details](#technical-details)
  - [Extraction & Cleaning (`extraction.py`)](#extraction--cleaning-extractionpy)
  - [Topic Modeling & Labeling (`nmf.py`)](#topic-modeling--labeling-nmfpy)
  - [LSTM Training (`train_lstm.py`)](#lstm-training-train_lstmpy)
  - [Story Generation (`generate.py`)](#story-generation-generatepy)
- [Configuration Tips](#configuration-tips)
- [Troubleshooting](#troubleshooting)
- [Data & Copyright Note](#data--copyright-note)
- [Command Summary](#command-summary)

---

## Features
- **Reproducible pipeline:** PDF → cleaned corpus → NMF topics → labeled corpus → LSTM training → story generation.
- **Genre conditioning:** each story is prefixed with `<P> GENRE </P>` so the LSTM learns genre-specific patterns.
- **Semantic boosting:** NMF keywords for the chosen genre increase relevant token probabilities at generation time.
- **Modern sampling:** **Top-P (nucleus)** sampling balances creativity and coherence.
- **Interactive CLI:** type a genre (even approximate); fuzzy matching corrects it and generates a story.

---

## Architecture (Pipeline Flow)

```

data/pdfs/*.pdf
│
├─ extraction.py  →  data/clean_pdfs/final_stories.txt
│                 (stories wrapped in <S> ... </S>)
│
├─ nmf.py         →  data/processed/final_stories_labeled.txt
│                 (prefix <P> GENRE </P> + <S> ... </S>)
│                 →  models/nmf_model.pkl + models/tfidf_vectorizer.pkl
│
├─ train_lstm.py  →  models/lstm_weights-*.keras (checkpoints)
│                 →  models/tokenizer.pkl + models/final_lstm_model.keras
│
└─ generate.py    →  story generation (Top-P + keyword boosting + fuzzy genre matching)

```

---

## Project Structure

### Simplified Tree
```

.
├── README.md
├── extraction.py
├── nmf.py
├── train_lstm.py
├── generate.py
├── data/
│   ├── pdfs/
│   ├── clean_pdfs/
│   └── processed/
└── models/


```

### Short Descriptions
- `README.md` — Project documentation: setup, pipeline steps, usage, configuration, troubleshooting, and data notes.
- `extraction.py` — Extracts PDF text, cleans it, segments stories with `<S>...</S>`, saves unified corpus.
- `nmf.py` — TF-IDF + NMF topics, prints top keywords, manual topic→genre map, labels stories with `<P>`.
- `train_lstm.py` — Builds tokenizer, creates sequences, trains multi-layer LSTM with callbacks, saves model and tokenizer.
- `generate.py` — Loads LSTM/tokenizer/NMF, fuzzy-corrects genre, generates stories with Top-P and keyword boosting.
- `data/` — Data workspace: source PDFs, cleaned corpus, processed labeled corpus for training and generation.
- `data/pdfs/` — Input PDFs containing stories; source material for extraction stage.
- `data/clean_pdfs/` — Cleaned corpus output (no genre tags yet), directly produced by extractor.
- `data/processed/` — Labeled corpus with `<P> GENRE </P>` prefixes; training-ready dataset.
- `models/` — Saved artifacts: NMF + TF-IDF pickles, tokenizer, LSTM checkpoints, and final model.


---

## Data Format (Tags)

This project relies on two simple tags for robustness and conditioning:

- **`<S> ... </S>`** — wraps a single story segment.
- **`<P> GENRE </P>`** — genre/theme prefix used as conditioning signal for the LSTM.

Example (after labeling):
```

<P> SOFIA_PRINCESS_MAGIC </P> <S> Once upon a time... </S>
```

---

## Requirements & Installation

### Recommended

* Python **3.10+**
* TensorFlow (Keras), scikit-learn, numpy
* `pypdf` for PDF extraction
* `python-Levenshtein` for fuzzy matching in `generate.py`

### Clean Installation (Virtualenv)

```bash
python -m venv .venv

# Linux/WSL:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

pip install --upgrade pip
pip install tensorflow scikit-learn numpy pypdf python-Levenshtein
```

---

## Quickstart (Full Pipeline)

### 1) Put PDFs into `data/pdfs/`

Example files (as in the repo layout):

* `data/pdfs/365_stories.pdf`
* `data/pdfs/disney_junior_stories.pdf`

> **Important:** `extraction.py` may contain hard-coded paths (e.g., WSL `/mnt/c/...`). Update them to your system.

### 2) Extract and clean the corpus

```bash
python extraction.py
```

Output:

* `data/clean_pdfs/final_stories.txt` (stories wrapped with `<S> ... </S>`)

### 3) Run NMF and label topics as genres

```bash
python nmf.py
```

What happens:

* TF-IDF + NMF runs and prints the top keywords per topic.
* You edit `MANUAL_GENRE_MAP` in `nmf.py` to map `topic_id → genre_name`.
* The script then writes a labeled dataset.

Output:

* `data/processed/final_stories_labeled.txt`
* `models/nmf_model.pkl`, `models/tfidf_vectorizer.pkl`

### 4) Train the LSTM on the labeled dataset

```bash
python train_lstm.py
```

Output:

* `models/lstm_weights-*.keras` (checkpoints)
* `models/tokenizer.pkl`
* `models/final_lstm_model.keras`

### 5) Generate stories (CLI)

```bash
python generate.py
```

* Type a genre/theme (can be approximate).
* The script fuzzy-matches it and generates until `</S>` or length limit.

---

## Technical Details

### Extraction & Cleaning (`extraction.py`)

* Extracts text from PDFs using `pypdf`.
* Cleans broken line breaks, merges hyphenated words, normalizes spacing/punctuation.
* Segments stories and writes them to a unified corpus as `<S> ... </S>` blocks.

### Topic Modeling & Labeling (`nmf.py`)

* Builds a TF-IDF representation (including unigrams + bigrams).
* Fits an NMF model to discover latent topics.
* Uses **manual topic→genre mapping** (`MANUAL_GENRE_MAP`) for controlled labeling.
* Prefixes each story with `<P> GENRE </P>` and saves NMF/TF-IDF artifacts for reuse.

> Best practice: keep `MANUAL_GENRE_MAP` consistent between `nmf.py` and `generate.py`.

### LSTM Training (`train_lstm.py`)

* Tokenizer keeps tags intact (important for conditioning tokens like `<P>`, `<S>`).
* Creates fixed-length sequences for next-token prediction.
* Trains a multi-layer LSTM with dropout and training callbacks:

  * checkpointing best `val_loss`
  * early stopping
  * learning rate reduction on plateau

### Story Generation (`generate.py`)

* Seeds generation with: `"<P> {GENRE} </P> <S>"` to set genre context.
* Uses **Top-P (nucleus) sampling** for controlled randomness.
* Applies **keyword boosting**: NMF keywords of the genre get higher probability.
* Supports fuzzy genre input using Levenshtein distance (keywords + genre names).

---

## Configuration Tips

1. **PDF paths / output paths**

   * If `extraction.py` uses WSL-style paths, update them for your machine.

2. **Number of NMF topics**

   * Tune `N_COMPONENTS` in `nmf.py`. More topics = finer genres, harder mapping.

3. **Manual topic→genre mapping**

   * Keep `MANUAL_GENRE_MAP` aligned in both `nmf.py` and `generate.py`.

4. **Which LSTM checkpoint to use for generation**

   * In `generate.py`, set the model path to your preferred checkpoint or final model.

5. **Creativity controls**

   * Adjust `TOP_P_VALUE`, `BOOST_FACTOR`, and max story length in `generate.py`.

---

## Troubleshooting

* **PDF/corpus not found**

  * Verify files exist in `data/pdfs/` and update any hard-coded paths in `extraction.py`.

* **No content found between `<S>` and `</S>`**

  * Your cleaned corpus is missing tags or is empty; re-run `extraction.py` and inspect output.

* **Levenshtein import error**

  * Install it: `pip install python-Levenshtein`.

* **Repetitive or incoherent text**

  * Try another checkpoint, adjust `TOP_P_VALUE`, reduce/increase `BOOST_FACTOR`, or retrain longer.

* **Model/tokenizer mismatch**

  * Ensure `generate.py` uses the tokenizer produced from the same training run.

---

## Data & Copyright Note

If your PDFs contain licensed content (e.g., commercial storybooks), use this repository for **education/research only**. Avoid redistributing original texts or derived datasets unless you have explicit permission or an appropriate license.

---

## Command Summary

```bash
python extraction.py
python nmf.py
python train_lstm.py
python generate.py
```

```
```
