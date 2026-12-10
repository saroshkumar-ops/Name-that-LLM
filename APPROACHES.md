# Approaches Log — Name That LLM

A complete chronological record of every approach, architectural experiment, bug diagnosis, ablation, and Kaggle submission across our **Name That LLM** (`18-class` Balanced Accuracy) pipeline.

> **Validation Contract:** All local and Kaggle GPU CV scores use strict **5-Fold `GroupKFold` on `prompt_id`**. All vectorizers, `TruncatedSVD` projections, `StandardScaler` transforms, typographic priors, and neural weights are fit strictly inside each training fold to prevent topic leakage onto unseen prompts.

---

## Master Progression Table

| Version | Approach / Architecture | 5-Fold `GroupKFold` CV | Kaggle Public LB | Submission Ref | Key Outcome |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v0** | Random Baseline ($1/18$) | `0.0556` | — | — | Theoretical lower bound |
| **v1** | Basic TF-IDF + `RidgeClassifier` | `0.2978` | — | — | Proved strong surface stylometry exists |
| **v2** | 24 Dense Stylometry + 70k Multi-Scale N-grams + Dual Linear (`Ridge` + `LogReg`) | `0.3615` | **`0.341`** | `59163159` | First official Kaggle baseline submission |
| **v3** | Hierarchical Lab→Model (`train_hierarchical.py`) + LightGBM SVD (`train_lgb.py`) + Dual Linear | `0.3634` | — | — | Tree + hierarchical signals marginally helped |
| **v4** | DeBERTa-v3 LoRA v1 (`0.1456`) + Flat Dual + Hierarchical + LightGBM | `0.3641` | — | — | Uncovered frozen `ContextPooler` bug in `peft` |
| **v5** | **5-Channel Forensic Stylometry** (`char`, `char_wb`, `word_shape`, `function_word`, `word`) + 47 Typography/Burstiness Metrics + Fold-Safe Typographic Gate | `0.3967` | **`0.361`** | `59238337` | **+2.0% LB jump** using topic-free stylometry & quote/em-dash priors |
| **v6** | **Deep Residual Stylometry MLP** (`ForensicStyleMLP` on `SVD-280` + 47 Forensics, 3 seeds) | `0.3782` | — | — | **+11.18%** over LightGBM SVD (`0.2664`) |
| **v7** | **Multimodal DeBERTa-v3 v2** (Fixed Pooler + `LoRA r=16` + 4-Layer Attn Pool + 47 Forensics) | `0.4042` (`0.3993` raw) | — | — | **+25.86%** jump over broken v1 DeBERTa (`0.1456`) |
| **v8** | **Phase 2 3-Way Geometric + Sibling + Sinkhorn Stack** (`0.45` Forensic v2 + `0.45` DeBERTa v2 + `0.10` ResMLP) | `0.4386` *(local)* / `0.4153` *(GPU)* | **`0.417`** | `59254064` | **+5.6% LB jump** via offline Kaggle GPU ensemble |
| **v9** | **Phase 3 4-Way Multi-Arch Stack** (+ `ModernBERT-base`, fixed unfrozen-backbone & `kaiming_uniform_` LoRA) | `0.4219` *(GPU)* | `0.414` | `59337836` | Recovered `+0.031` DeBERTa GPU CV (`0.357->0.388`); `ModernBERT` added `+0.003` Geo gain |
| **v10** | **Phase 4 Perplexity + Binoculars + `DeBERTa-v3-base` + `LightGBM`** (`Qwen2.5-0.5B` Instruct & Base NAP-36 + `86M` DeBERTa-base) | `0.4305` *(GPU)* | **`0.425`** | `59391734` | **+1.1% LB** over v9; verified `LightGBM` + Binoculars diversity |
| **Team Peak** | `v5` Dual-T4 (`ModernBERT` + Fixed PEFT `DeBERTa` + `Qwen2.5/Qwen3/SmolLM2` NAP-60 + `LGBM` + `ResMLP`) | `0.4486` *(GPU)* | **`0.436`** | `59347236` | Team's highest Public LB submission |

---

## Detailed Breakdown of Approaches

### 1. Phase 1 — Classical Stylometry & Multi-Paradigm Baselines (`v1`–`v4`, Public LB: `0.341`)
- **What we did:**
  - `src/baseline.py`: Verified `GroupKFold(n_splits=5)` on `prompt_id` with TF-IDF + `RidgeClassifier` (`0.2978` CV).
  - `src/features.py` & `src/train_fe.py`: Engineered `24` dense stylometric features (word/sentence length, punctuation ratios, type-token ratio, bullet/markdown counts) combined with `70,000` multi-scale TF-IDF n-grams (`char 2-5`, `char_wb 3-5`, `word 1-2`). Blended `0.94 Ridge + 0.06 LogisticRegression` -> **`0.3615` CV** / **`0.341` Public LB** (`59163159`).
  - `src/train_hierarchical.py` & `src/train_lgb.py`: Added a 2-stage AI-lab-to-model classifier (`0.3446` CV) and `LightGBM` on `SVD-150 + 24` features (`0.2664` CV).
  - `src/blend_all.py`: Blended Flat Dual + Hierarchical + LightGBM + DeBERTa v1 (`0.3641` CV).
- **Key Bottlenecks Identified:**
  1. **Prediction Cannibalism:** Dominant models (`gemini-3.1-pro-preview`, `claude-opus-5`, `gpt-6-astra`) were predicted `>200` times each (true count `150`), starving subtle sibling models (`50–80` predictions) and hurting Balanced Accuracy.
  2. **DeBERTa v1 Failure (`0.1456` CV):** `peft` with `modules_to_save=["classifier"]` on `DebertaV2ForSequenceClassification` left `pooler.dense.weight` and `pooler.dense.bias` randomly initialized and frozen (`requires_grad=False`), scrambling `[CLS]` representations before the classification head.

---

### 2. Phase 2A — Topic-Free Forensic Stylometry (`v5`, Public LB: `0.361`)
- **Discovery (`src/forensic_eda.py`):** Probing `data/train.csv` revealed deterministic typographic fingerprints across model families:
  - **Spaced Em-Dash (` — `):** Appears in `claude-opus-4-6` (`26.7%`), `claude-opus-5` (`25.3%`), `glm-5.3` (`3.3%`), `glm-5.3-flash` (`2.0%`), and **`0.0%`** in all other 14 models.
  - **Smart Apostrophes (`’` / `‘`):** **`0.0%`** across all 5 Claude and 2 GLM models, vs. `52.7%` in `gpt-5.6-sol` (`0.0%` straight `'`).
- **Architecture (`src/features_v2.py`, `src/train_forensic_v2.py`, `src/sinkhorn.py`):**
  - Replaced topic-sensitive raw words with **5-Channel Sparse Representations**: `char (2–5)`, `char_wb (3–5)`, **Word-Shape** (`to_word_shape`, masking content words into casing/digit patterns), **Function-Words** (`to_function_text`, keeping only closed-class stopwords/punctuation), and `word (1–2)`.
  - Expanded dense stylometry from `24 -> 47` features (curly/straight quote shares, spaced/unspaced em-dashes, Guiraud Root TTR, Hapax ratio, sentence burstiness CV, hedging/transition markers).
  - Added a **Fold-Safe Typographic Gate** (`apply_fold_safe_typo_priors`) and blended `0.65 Ridge + 0.28 LogReg + 0.07 LinearSVC` -> **`0.39674` CV** and **`0.361` Public LB** (`59238337`, **+2.0% LB**).

---

### 3. Phase 2B — Deep Residual MLP & Multimodal DeBERTa-v3 v2 (`v6`–`v8`, Public LB: `0.417`)
- **Deep Residual Stylometry MLP (`src/train_mlp_v2.py`):**
  - 3-seed PyTorch `ForensicStyleMLP` (`LayerNorm -> Linear -> GELU -> Dropout -> ResidualMLPBlock`) over `TruncatedSVD-280` + `47` dense forensic features -> **`0.37820` CV** (`+11.18%` over LightGBM SVD).
- **Multimodal `ForensicDeBERTaClassifier` (`src/train_deberta_v2.py`):**
  - Fixed the frozen `ContextPooler` bug by loading `AutoModel` directly.
  - Added **Weighted 4-Layer Attention Pooling** (`WeightedLayerAttentionPooling`: learned softmax weights across the last 4 hidden layers + concatenated Mean Pooling and Learned Attention Pooling).
  - Fused the `2H` transformer embedding with the `47` forensic stylometry features via `LayerNorm + MLP`, trained with `LoRA r=16` and differential learning rates (`3e-4` LoRA / `1e-3` head) -> **`0.39934` raw / `0.40415` Sinkhorn CV** (`+25.86%` over v1).
- **3-Paradigm Geometric Fusion + Sibling Refinement + Sinkhorn (`src/blend_v2.py`, `src/sibling_refine.py`):**
  - Geometric log-probability blend: `Geo(0.45 Forensic v2, 0.45 DeBERTa v2, 0.10 ResMLP)` (`0.43230` local CV).
  - **Within-Lab Sibling Specialists (`beta=0.20`):** Dedicated intra-family classifiers (`anthropic`, `openai`, `google`, `zhipu`) sharpening fine-grained model boundaries (`0.43637` CV).
  - **Sinkhorn-Knopp Marginal Balancing (`alpha=0.20`):** Iterative row/column probability normalization toward uniform class marginals to eliminate prediction cannibalism -> **`0.43859` local CV** (`0.41526` offline GPU) -> **`0.417` Public LB** (`59254064`, **+5.6% LB**).

---

### 4. Phase 3 — 4-Way Multi-Architecture Ensemble with `ModernBERT-base` (`v9`, Public LB: `0.414`)
- **Motivation:** `DeBERTa-v3` uses a **SentencePiece** tokenizer that normalizes some whitespace/formatting. We paired it with **`ModernBERT-base`** (`149M`, 22 layers, `k1y0sh1/ntl-modernbert-base-hf` offline), which uses a **BPE tokenizer** (preserving newlines, indentation, and Markdown verbatim), **RoPE**, and **GeGLU** blocks, with LoRA targeting `['Wqkv', 'Wo', 'Wi']`.
- **Critical Pure-PyTorch LoRA Bug Fixes (`src/build_submission_v4_modernbert_gpu_nb.py`):**
  1. **Unfrozen Backbone Embeddings:** In our v3 offline notebook (which avoided `peft` wheel dependencies), `inject_lora()` froze replaced linear layers *but forgot to freeze non-LoRA backbone weights* (`word_embeddings`, `LayerNorm`). Freezing `self.backbone.parameters()` before `inject_lora(...)` reduced trainable params to `1.44%` (DeBERTa) and `2.69%` (ModernBERT) and boosted Kaggle GPU DeBERTa OOF from `0.35711 -> 0.38821`.
  2. **Initialization Variance:** Replaced `torch.randn(...) / sqrt(r)` with `nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))` to match `peft`.
- **Result:** Adding `20%` `ModernBERT-base` improved 4-way geometric CV over 3-way (`0.41711 -> 0.42006`), reaching **`0.42190` Kaggle GPU OOF** and **`0.414` Public LB** (`59337836`).

---

### 5. Phase 4 — Neural Token Perplexity, Binoculars, `DeBERTa-v3-base`, & `LightGBM` (`v10`, Public LB: `0.425`)
- **Motivation (`src/build_submission_v5_perplexity_gpu_nb.py`):** Move beyond surface text to **generative distribution fingerprinting**.
- **Stage 0 — Frozen Causal LM Perplexity & Binoculars (`36` features):**
  - Ran frozen `Qwen2.5-0.5B-Instruct` and `Qwen2.5-0.5B-Base` offline on Kaggle T4.
  - **VRAM Fix:** Because Qwen2.5's `151,936`-token vocabulary caused `float32` logits at `batch_size=16` to OOM (`11.2 GB`), we processed `F.log_softmax`, entropy, and `topk` row-by-row at `batch_size=4` (`0.23 GB` peak per row).
  - Extracted per-model token NLL stats (mean, std, median, P10, P90), predictive entropy $H_M$, surprisal gap ($\text{NLL} - H_M$), head/tail NLL & surprisal slope, Top-$1/5/20/100$ sampling rank hit rates, and **Binoculars Instruct-vs-Base ratios** (`NLL_inst / NLL_base`, `NLL_inst - NLL_base`, `Entropy_inst / Entropy_base`).
- **Model Scaling & GBDT Fusion:**
  - Upgraded `DeBERTa-v3-small (44M)` -> **`DeBERTa-v3-base (86M)`** fusing `47 Forensic + 36 NAP = 83` dense features (`0.38567` CV).
  - Added multi-class **`LightGBM`** (`0.29781` standalone) on `SVD-160 + 83` dense features to capture sharp threshold splits on perplexity/typography ratios.
  - **4-Way Geometric Blend (`0.35 Forensic + 0.20 LightGBM + 0.10 ResMLP + 0.35 DeBERTa-base`) + Sibling + Sinkhorn** reached **`0.43046` Kaggle GPU OOF** and **`0.425` Public LB** (`59391734`).

---

## Key Takeaways & Lessons Learned
1. **Validation discipline beats leaderboard chasing:** Every gain in our local/GPU 5-fold `GroupKFold` CV (`0.3615 -> 0.3967 -> 0.4153 -> 0.4305 -> 0.4486`) tracked reliably with Public LB (`0.341 -> 0.361 -> 0.417 -> 0.425 -> 0.436`).
2. **Always inspect hidden model states and trainable parameter counts:** Two silent bugs—a frozen `ContextPooler` in `DebertaV2ForSequenceClassification` (`-0.258` CV) and unfrozen backbone embeddings in custom LoRA (`-0.031` CV)—cost far more than hyperparameter choices.
3. **True multi-paradigm diversity matters:** Combining sparse linear TF-IDF/word-shape models, tree thresholds (`LightGBM` on Binoculars/perplexity), residual MLPs, SentencePiece transformers (`DeBERTa-v3`), and BPE transformers (`ModernBERT-base`) consistently outperformed any single model family.
