# Name That LLM (Kaggle Featured Code Competition)

An end-to-end, reproducible Machine Learning & NLP pipeline for AI authorship attribution built for the Kaggle **Name That LLM** competition.

## 📌 Problem Overview
Given short, anonymized text passages (40–250 words) answering various prompts, the objective is to predict which of the **18 frontier Large Language Models** wrote each passage.

* **Target Variable:** `model` (18 classes across 6 AI labs: OpenAI, Google, Anthropic, Qwen, Zhipu AI, Moonshot AI)
* **Evaluation Metric:** **Balanced Accuracy Score** (macro-averaged recall across all 18 classes)
* **Dataset Characteristics:**
  * Training: 2,699 text passages across 150 unique prompts (`prompt_id`)
  * Testing: ~4,000 hidden test passages generated from **unseen prompts**
* **Submission Format:** Code competition writing `submission.parquet` (`id`, `model`) with GPU runtime $\le$ 9 hours and no internet access.

## 📂 Repository Structure
```
Name-that-LLM/
├── data/                    # Raw Kaggle competition files (git-ignored)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.parquet
├── notebooks/               # Exploratory Data Analysis & experiments
├── src/                     # Modular ML & NLP codebase
│   ├── __init__.py
│   ├── metrics.py           # Evaluation utilities (Balanced Accuracy, Per-class Recall)
│   ├── eda.py               # Dataset profiling & stylometry analysis
│   ├── features.py          # Stylometric, lexical, & structural feature extraction
│   └── train.py             # GroupKFold (prompt_id) cross-validation pipeline
├── submissions/             # Generated submission Parquet/CSV files (git-ignored)
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Setup & Installation
```bash
# Clone the repository
git clone https://github.com/saroshkumar-ops/Name-that-LLM.git
cd Name-that-LLM

# Install dependencies
pip install -r requirements.txt
```

## 📊 Pipeline Methodology
1. **Validation Scheme:** GroupKFold on `prompt_id` to strictly emulate the test set's unseen prompt distribution without topic leakage.
2. **Feature Engineering & Stylometry:**
   * Character and word n-grams (sub-word tokenization and formatting signatures).
   * Structural markers (bullet points, markdown tags, punctuation frequency, casing).
   * Length, sentence complexity, and vocabulary richness metrics.
3. **Modeling Strategy:**
   * Classical stylometry baselines (TF-IDF + Ridge / Logistic Regression / LightGBM).
   * Transformer fine-tuning (DeBERTa-v3 sequence classification).
   * Ensembling with rank-adjusted class probability calibration.
