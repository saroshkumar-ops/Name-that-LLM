# Name That LLM — Kaggle Featured Code Competition

An end-to-end Deep Learning, NLP, and Forensic Stylometry pipeline for **18-class closed-world LLM authorship attribution**, built for the Kaggle **Name That LLM** competition and our 5th-Semester Deep Learning Course Project (`26ECSC309 / 26ECSP309`, KLE Technological University).

---

## Problem Overview

Given short anonymized text passages (`40–250` words) generated in response to prompts, the objective is to predict which of **18 frontier Large Language Models** authored each passage:

- **Target (`model`):** 18 classes across 6 AI labs:
  - **Anthropic:** `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`
  - **OpenAI:** `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`
  - **Google:** `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`
  - **Zhipu AI:** `glm-5.3`, `glm-5.3-flash`
  - **Alibaba:** `qwen3.8-max`
  - **Moonshot AI:** `kimi-k3`
- **Evaluation Metric:** **Balanced Accuracy** (macro-averaged recall across all 18 classes).
- **Dataset:**
  - `data/train.csv`: `2,699` passages across `150` unique `prompt_id` groups.
  - `data/test.csv`: Hidden test passages generated from **unseen prompts**.
- **Competition Constraints:** Kaggle Code Competition (`enable_internet: false`), GPU runtime `<= 9 hours`, outputting `submission.parquet` (`['id', 'model']`).

---

## Score Progression Summary

| Submission Ref | Pipeline | Local / GPU 5-Fold CV | Kaggle Public LB |
| :--- | :--- | :---: | :---: |
| `59163159` | **v2:** Dual Linear Stylometry Baseline (`Ridge` + `LogReg`) | `0.3615` *(local)* | **`0.341`** |
| `59238337` | **v5:** 5-Channel Forensic Stylometry + Typographic Gate | `0.3967` *(local)* | **`0.361`** |
| `59254064` | **v8:** Multimodal `DeBERTa-v3-small` + Forensic v2 + `ResMLP` + Sibling + Sinkhorn | `0.4386` *(local)* / `0.4153` *(GPU)* | **`0.417`** |
| `59337836` | **v9:** 4-Way Multi-Arch (`DeBERTa-v3-small` + `ModernBERT-base` + Forensic + `ResMLP`) | `0.4219` *(GPU)* | **`0.414`** |
| `59391734` | **v10:** `Qwen2.5-0.5B` Perplexity + Binoculars + `DeBERTa-v3-base` + `LightGBM` + Forensic + `ResMLP` | `0.4305` *(GPU)* | **`0.425`** |
| `59347236` | **Team Peak (`v5` Dual-T4):** `ModernBERT` + `DeBERTa` + `Qwen/SmolLM2` NAP-60 + `LGBM` + `ResMLP` | `0.4486` *(GPU)* | **`0.436`** |

For a complete technical write-up of **every approach, ablation, bug diagnosis, and mathematical formulation** we tested, see **[APPROACHES.md](./APPROACHES.md)** (and **[GUIDE.md](./GUIDE.md)** / **[GUIDE.pdf](./GUIDE.pdf)** for course project guidelines).

---

## Key Methodological Pillars

1. **Leak-Free Validation (`GroupKFold` on `prompt_id`):**
   Every vectorizer, SVD projection, scaler, typographic prior, and neural model is fit strictly inside each fold so unseen-prompt generalization mirrors the hidden Kaggle test set.
2. **Topic-Free Forensic Stylometry (`src/features_v2.py`):**
   Word-shape masking (`to_word_shape`), function-word masking (`to_function_text`), and `47` dense punctuation/typography/burstiness metrics (spaced vs. unspaced em-dashes, curly vs. straight apostrophes, Guiraud Root TTR, Hapax ratio).
3. **Multi-Architecture Deep Learning (`src/train_deberta_v2.py`, `src/train_modernbert.py`, `src/train_mlp_v2.py`):**
   - `DeBERTa-v3` (`small` & `base`) with frozen-backbone LoRA (`r=16`, `kaiming_uniform_`), **Weighted 4-Layer Attention Pooling**, and dense forensic fusion.
   - `ModernBERT-base` (`BPE` tokenizer preserving whitespace/formatting + RoPE + GeGLU).
   - 3-seed `LayerNorm + GELU` Residual MLP (`ForensicStyleMLP`) on `SVD-280 + Dense`.
4. **Neural Token Perplexity & Binoculars Cross-Perplexity (`src/build_submission_v5_perplexity_gpu_nb.py`):**
   Frozen `Qwen2.5-0.5B-Instruct` and `Qwen2.5-0.5B-Base` forward passes extracting `36` log-likelihood, predictive entropy, surprisal-slope, Top-$k$ rank-histogram (`1/5/20/100`), and Instruct-vs-Base Binoculars features, paired with `LightGBM`.
5. **Log-Probability Geometric Fusion & Calibration (`src/blend_v2.py`, `src/sibling_refine.py`, `src/sinkhorn.py`):**
   Geometric log-probability blending + Within-Lab Sibling Refinement + Sinkhorn-Knopp marginal balancing to counter class-prediction cannibalism.

---

## Repository Structure

```text
Name-that-LLM/
├── data/                                        # Raw competition files (git-ignored)
├── submissions/                                 # Local OOF/test .npy & .csv outputs (git-ignored)
├── src/
│   ├── metrics.py                               # 18-class label maps & Balanced Accuracy evaluator
│   ├── eda.py / forensic_eda.py                 # Prompt balance & typographic signature probes
│   ├── features.py / features_v2.py             # 24 baseline -> 47 forensic metrics & topic masking
│   ├── sinkhorn.py                              # Sinkhorn-Knopp balancing & fold-safe typo gate
│   ├── sibling_refine.py                        # Within-lab sibling specialist models & blending
│   ├── baseline.py / train_fe.py                # v1 TF-IDF & v2 Dual Linear Stylometry
│   ├── train_hierarchical.py / train_lgb.py     # Lab->Model hierarchy & LightGBM SVD baseline
│   ├── train_forensic_v2.py                     # 5-Channel Forensic Linear + Typo Gate (0.3967 CV)
│   ├── train_mlp_v2.py                          # 3-seed Residual Stylometry MLP (0.3782 CV)
│   ├── train_deberta.py / train_deberta_v2.py   # DeBERTa-v3 LoRA v1 -> v2 (0.1456 -> 0.4042 CV)
│   ├── train_modernbert.py                      # ModernBERT-base LoRA + 4-Layer Attn Pool
│   ├── blend_all.py / blend_v2.py               # Simplex/Nested-CV geometric & linear blending
│   └── build_submission_v*_nb.py                # Reproducible offline Kaggle notebook generators
├── notebooks/
│   ├── submission_pipeline.ipynb                # v2 Dual Linear Kaggle submission
│   ├── submission_pipeline_v2.ipynb             # v5 5-Channel Forensic Kaggle submission
│   ├── submission_pipeline_v3_gpu.ipynb         # v8 Multimodal DeBERTa-v3 GPU submission
│   ├── submission_pipeline_v4_gpu.ipynb         # v9 4-Way ModernBERT + DeBERTa GPU submission
│   ├── submission_pipeline_v5_gpu.ipynb         # v10 Perplexity/Binoculars + DeBERTa-base GPU
│   └── v*_*/kernel-metadata.json                # Kaggle CLI kernel push configs
├── APPROACHES.md                                # Detailed log of all approaches & ablations
├── GUIDE.md / GUIDE.tex / GUIDE.pdf             # Team & Deep Learning course project guide
├── requirements.txt
└── README.md
```

---

## Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/saroshkumar-ops/Name-that-LLM.git
cd Name-that-LLM

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download competition data (requires ~/.kaggle/kaggle.json)
kaggle competitions download -c name-that-llm -p data
```

### Run Local Benchmarks (5-Fold `GroupKFold` CV)
```bash
python src/forensic_eda.py       # Typographic signature discovery
python src/train_forensic_v2.py  # 5-Channel Forensic Stylometry (0.3967 CV)
python src/train_mlp_v2.py       # Residual Stylometry MLP (0.3782 CV)
python src/train_deberta_v2.py   # Multimodal DeBERTa-v3 LoRA v2 (0.4042 CV)
python src/blend_v2.py           # Geometric + Sibling + Sinkhorn Fusion (0.4386 CV)
```

### Generate & Push Offline Kaggle GPU Notebooks
```bash
python src/build_submission_v5_perplexity_gpu_nb.py
kaggle kernels push -p notebooks/v5_perplexity_gpu
```
