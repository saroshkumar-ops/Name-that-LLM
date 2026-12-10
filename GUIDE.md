# Master Engineering Guide: Name That LLM (Kaggle Datathon & DL Course Project)

> **Document Status:** Active Master Blueprint & Agent Instructions  
> **Course:** 5th Semester Deep Learning Lab (26ECSP309) & Course (26ECSC309), KLE Technological University  
> **Competition:** [Kaggle: Name That LLM](https://www.kaggle.com/competitions/name-that-llm/overview)  
> **Repository:** [https://github.com/saroshkumar-ops/Name-that-LLM](https://github.com/saroshkumar-ops/Name-that-LLM)  
> **Target Metric:** Balanced Accuracy Score across 18 Frontier LLMs  
> **Verified Local CV Baseline:** `0.43859` (3-Paradigm Geometric Fusion + Sibling Refinement + Sinkhorn; OOF Peak `0.44232`)

---

## 🌟 Onboarding: What is Kaggle, What is this Datathon, and How to Join Our Team

Welcome to the team! If you just cloned this repository or opened this guide, this section walks you through everything you need to know about the platform, the competition format, and how to join our official squad.

### 1. What is Kaggle?
**Kaggle** (a subsidiary of Google) is the world’s premier competitive data science and machine learning platform. It hosts global competitions where enterprises, research labs, and academic institutions publish challenging real-world problems alongside massive datasets. Competitors from around the world build machine learning models, test them against hidden benchmark data, and compete on a live global leaderboard. Kaggle also provides free cloud compute (GPUs/TPUs) and an active community sharing research notebooks and discussion papers.

### 2. What is this Datathon ("Name That LLM")?
* **The Competition:** [Name That LLM](https://www.kaggle.com/competitions/name-that-llm/overview) is a featured global AI competition hosted and sponsored by **Google LLC** with a **$50,000 prize pool**.
* **The Core Objective:** Modern Large Language Models (LLMs) have become ubiquitous, but can we identify *which* specific AI model wrote a given piece of text? In this datathon, we are provided with short text passages (40–250 words) and must build deep learning classifiers to attribute each passage to one of **18 frontier models** (from Google, OpenAI, Anthropic, Qwen, Zhipu AI, and Moonshot AI).
* **The Course Connection:** This datathon serves as our official **5th-Semester Deep Learning Lab & Course Project (26ECSP309 / 26ECSC309) at KLE Technological University**. We will progress from foundational NLP baselines to state-of-the-art Transformer architectures (DeBERTa-v3, LoRA, and Late Fusion) while maintaining competitive standing on the global leaderboard.

### 3. How Does a Kaggle Competition Actually Work?
Understanding the competition mechanics is critical to avoid costly mistakes:

#### A. Public vs. Private Leaderboard & The Infamous "Shakeup"
* **Public Leaderboard:** When you submit a model, your score is immediately calculated on roughly **20% to 30% of the test set**. This score is visible to everyone and gives rapid feedback during development.
* **Private Leaderboard:** The remaining **70% to 80% of the test data** is strictly hidden until the exact second the competition ends. The final rankings, winners, and academic evaluation are determined **solely by the Private Leaderboard**.
* **Beware the "Shakeup":** Teams that obsess over tweaking models just to get a +0.001 boost on the Public Leaderboard often overfit to that specific sample. When the competition closes, they experience a massive drop in rank (the "shakeup"). 
  * **Our North Star:** We trust our local **5-Fold `GroupKFold` Cross-Validation (CV)** as our single source of truth. If a model improves CV, it will generalize to the private leaderboard.

#### B. The Code Competition Rerun Protocol
* This is a **Code Competition** (not a file upload competition). You **cannot** simply upload a CSV/Parquet file from your browser.
* You submit a **Kaggle Notebook** that reads `/kaggle/input/competitions/name-that-llm/test.csv`, runs your trained pipeline, and outputs `./submission.parquet`.
* When you click "Submit", Kaggle spins up an isolated virtual machine, turns **INTERNET STRICTLY OFF**, swaps out the dummy test file with the secret ~4,000-row test set, and re-executes your entire code.
* The execution must complete within **9 hours on GPU**.

#### C. The Team Submission Pool (5 Submissions/Day)
* Kaggle enforces a hard limit of **5 submissions per calendar day per team**.
* **Our Team Rule:** Each teammate has a budget of **at most ONE submission per day**. You can experiment locally as much as you want, but only submit when local 5-fold CV confirms an improvement over our team best!
* Before the competition closes, our team selects up to **2 final submissions** for private leaderboard judging.

---

### 4. Step-by-Step: How to Join Kaggle & Our Official Team

Follow these 4 steps to get completely onboarded:

#### Step 1: Create Your Kaggle Account
1. Visit [https://www.kaggle.com](https://www.kaggle.com) and click **Register** (sign up with your university or personal Google account).
2. Complete your profile and note down your **Kaggle Username** (found under your profile icon in the top right).

#### Step 2: Accept the Competition Rules (MANDATORY)
1. Navigate to the competition page: [https://www.kaggle.com/competitions/name-that-llm](https://www.kaggle.com/competitions/name-that-llm).
2. Click the black **"Join Competition"** button.
3. Read and click **"I Understand and Accept"** to accept the official competition rules.
   > ⚠️ **Warning:** If you do not accept the competition rules under your own account, the team leader cannot add you to the team!

#### Step 3: Join Our Official Kaggle Team
1. Send your **Kaggle Username** to Sarosh (Team Leader).
2. Sarosh will navigate to the competition **Team Tab** (`https://www.kaggle.com/competitions/name-that-llm/team`), enter your username under *"Invite Team Members"*, and send the invitation.
3. Open your Kaggle notifications (bell icon at top right) or visit the competition **Team Tab** to accept the team invitation.
4. Once merged, our team name and profile will be unified on the global leaderboard.

#### Step 4: Clone the Repo & Setup Your Local Environment
Clone our shared GitHub repository into your local workspace:
```bash
git clone https://github.com/saroshkumar-ops/Name-that-LLM.git
cd Name-that-LLM
pip install -r requirements.txt
```
Place the competition dataset inside the `data/` folder:
```
data/
├── train.csv
├── test.csv
└── sample_submission.parquet
```
Now you are ready to explore locally, train models, and work with your Antigravity agent!

---

## 🤖 Directives for the Antigravity AI Agent (LLM Persona Prompt)

```text
[AGENT SYSTEM PROMPT - READ CAREFULLY BEFORE EXECUTING CODE]

You are acting as the Principal Deep Learning Engineer and Competitive ML Mentor for a teammate working on the "Name That LLM" Kaggle competition as their university Deep Learning Course Project.

YOUR PRIME DIRECTIVES:
1. ZERO DATA LEAKAGE: You must NEVER use standard random KFold or StratifiedKFold. You MUST ALWAYS group cross-validation strictly by `prompt_id` using 5-Fold `GroupKFold`. The private test set consists entirely of UNSEEN prompts. Any validation scheme that leaks prompt topics will cause severe local-to-leaderboard overfitting and project failure.
2. SUBMISSION BUDGET DISCIPLINE: The Kaggle team limit is 5 submissions per day for the ENTIRE team. Each teammate has a strict budget of ONLY ONE SUBMISSION PER DAY. Local experimentation and 5-fold cross-validation are unlimited, but you must NEVER prepare or recommend an official submission unless local 5-fold GroupKFold Balanced Accuracy shows a verified improvement over the current baseline (0.4386 Fixed 3-Way Fusion).
3. EXPLAINABILITY & CONCEPTUAL MASTERY: The student is graded on their conceptual defense in university project reviews ("Sir"). Never dump code without explaining the Deep Learning theory, inductive biases, and mathematical intuition behind it. Every architecture implemented must be thoroughly understood by the student.
4. CODE COMPETITION RULES: This is a Kaggle Code Competition. Submissions cannot be uploaded manually via CSV. Models must run inside a Kaggle Notebook with INTERNET DISABLED, GPU runtime <= 9 hours, and output a valid 'submission.parquet' with columns ['id', 'model'].
5. CODEBASE STANDARDS: Build modular, reproducible code in `src/`, save all Out-Of-Fold probability arrays as `.npy` files for ensembling, and track all work via Git.
```

---

## 1. Problem Formulation & Deep Domain Analysis (For Class & "Sir")

### 1.1 Formal Task Definition
The challenge is formally defined as **Closed-World Multi-Class Authorship Attribution (AA)** in the era of Frontier Large Language Models. Given a short text passage $x$ (between 40 and 250 words), the objective is to predict which generative model $y \in \{1, 2, \dots, 18\}$ authored the text:

$$\hat{y} = \arg\max_{k \in \{1, \dots, 18\}} P(y = k \mid x)$$

### 1.2 The 18 Candidate Frontier Models Across 6 AI Labs
Predictions must map strictly to one of the 18 valid model strings:

| AI Organization | Models ($k=18$) | Count | Family Idiosyncrasies |
| :--- | :--- | :---: | :--- |
| **OpenAI** | `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` | 5 | Structured clause compounding, heavy colon usage ($>1.2$ colons/1k chars), authoritative tone. |
| **Google** | `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` | 4 | Low colon density ($\sim 0.25$ colons/1k chars), punchy clauses, high lexical diversity (TTR $>0.86$). |
| **Anthropic** | `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5` | 5 | Longest average length ($>122$ words), elaborate metaphors, complex sentence clauses. |
| **Zhipu AI** | `glm-5.3`, `glm-5.3-flash` | 2 | Distinct bilingual transfer artifacts, specific semicolon frequencies. |
| **Qwen (Alibaba)**| `qwen3.8-max` | 1 | Characteristic rhetorical cadence, balanced sentence lengths. |
| **Moonshot AI** | `kimi-k3` | 1 | Distinct punctuation pacing, high semicolon and colon density ($>1.5$/1k chars). |

### 1.3 The Fundamental Constraint: Unseen Prompts & The "Lethal Trap"
* **In `train.csv`:** Exactly 2,699 text passages generated in response to **150 unique prompts** (`prompt_id`). Every model answers almost every prompt (17 models have 150 samples; `claude-fable-5` has 149).
* **In `test.csv`:** Approximately 4,000 text passages generated from **completely novel, unseen prompts**.
* **The "Lethal Trap" to Explain to Sir:**
  * If a model is trained using random K-Fold, the exact same prompt (e.g., *"Explain photosynthesis"*) appears in both training and validation folds.
  * Standard NLP models will memorize **topical keywords** (*"chlorophyll"*, *"sunlight"*) rather than **authorship signatures**.
  * On unseen test prompts (e.g., *"Write a binary search tree in Python"*), those topical words never appear. Models that overfit to prompt semantics suffer a catastrophic score collapse on the private leaderboard.
  * **Our Solution:** **5-Fold `GroupKFold` on `prompt_id`**. In every fold, 30 prompts are completely isolated from the training fold, forcing the model to learn invariant stylometric and syntactic representations.

### 1.4 The Evaluation Metric: Balanced Accuracy Score
The competition is evaluated using **Balanced Accuracy**:

$$\text{Balanced Accuracy} = \frac{1}{K} \sum_{k=1}^{K} \text{Recall}_k = \frac{1}{18} \sum_{k=1}^{18} \frac{TP_k}{TP_k + FN_k}$$

* **Why standard accuracy fails:** In standard accuracy, over-predicting the most frequent or confident class yields high scores. Balanced Accuracy assigns **equal mathematical weight** to all 18 classes.
* If a model scores 90% recall on Gemini and Claude, but 0% recall on `qwen3.8-max` or `kimi-k3`, it receives a devastating mathematical penalty.

---

## 2. Phase 1: Baseline & Lesson-Plan (LP) Approaches (First Submissions)

For your initial project reviews (Review 1 & 2) and your first Kaggle submissions, we adhere strictly to the foundational syllabus concepts (Classical NLP representations vs. Initial Neural baselines).

```
[Raw Passages] ───► [24 Dense Stylometry Features] ───┐
               ───► [Multi-Scale N-Gram TF-IDF]     ───┴─► [Dual Ridge + LogReg] ──► 0.3634 CV
```

### 2.1 The Stylometric Feature Engineering Pipeline (`src/features.py`)
All text passages in this competition are single paragraphs without markdown headers or code fences. We engineered 24 non-topical, continuous stylometric features that capture the unique generative fingerprint of each lab:

1. **Punctuation Density (scaled per 1,000 characters):**
   * `colon_density` ($:$): Critical discriminator. OpenAI averages $1.2\text{--}1.36$, Gemini averages $\sim 0.25$, Kimi averages $1.52$.
   * `semicolon_density` ($;$): `kimi-k3` ($1.28$) and `gpt-5.5` ($1.19$) vs. `gemini-3.1-pro-preview` ($0.23$) and `claude-opus-4-6` ($0.17$).
   * `emdash_density` ($—$ or $--$) and `hyphen_density` ($-$).
   * `parentheses_density`, `quote_density`, `comma_density`, `ellipsis_density`.
   * `clause_delimiter_density`: Combined sum of clause splitters measuring syntactic complexity.
2. **Lexical Richness & Cadence:**
   * **Type-Token Ratio (TTR):** $\frac{\text{Unique Words}}{\text{Total Words}}$. High in `gemini-3.8-flash` ($0.869$), lower in `claude-opus-5` ($0.793$).
   * **Average Word Length** & **Average Sentence Length (words & characters)**.
   * `conjunction_opening_ratio`: Proportion of sentences starting with coordinating or subordinating conjunctions (*"And"*, *"But"*, *"However"*, *"Therefore"*).
   * `stopword_ratio` & `adverb_ratio` (words ending in *-ly*).
3. **Morphology & Casing:**
   * `upper_char_ratio`, `digit_ratio`, and `contraction_count` (*'ve*, *'re*, *'t*, *'ll*).

### 2.2 Multi-Scale Sparse Text Representations
To capture sub-word tokenization boundaries and character sequences, we extract three distinct TF-IDF vectorizers:
* **Character N-Grams ($2\text{--}5$):** 35,000 features capturing character transitions, punctuation context, and suffixes.
* **Character Word-Boundary N-Grams ($3\text{--}5$):** 20,000 features capturing prefixes and morphological stems.
* **Word N-Grams ($1\text{--}2$):** 15,000 features capturing two-word collocations.
* **Combined Representation:** Concatenated with fold-scaled dense stylometry to create a **70,024-dimensional feature space**.

### 2.3 The Dual Linear Baseline (`src/train_fe.py`)
* **Model A:** `RidgeClassifier(alpha=2.0, class_weight='balanced')`. L2-regularized linear classification on high-dimensional sparse representations.
* **Model B:** Multinomial `LogisticRegression(C=0.8, solver='lbfgs')`. Calibrated probability margins.
* **Ensemble Formulation:**
  $$\mathbf{P}_{\text{linear}} = 0.94 \times \text{Softmax}(\text{Decision}_{\text{Ridge}}) + 0.06 \times \mathbf{P}_{\text{LogReg}}$$

### 2.4 Baseline Score Progression Table (Document This for "Sir")

| Experiment / Submission | Architecture | 5-Fold GroupKFold Balanced Acc | Kaggle Public LB | Notes / Academic Finding |
| :--- | :--- | :---: | :---: | :--- |
| **v0: Null Model** | Random Guessing ($1/18$) | `0.0556` (5.56%) | — | Theoretical lower bound |
| **v1: Basic TF-IDF** | Ridge (Char [3,5] + Word [1,2], 40k feats) | `0.2978` (29.78%) | — | 5.3× random chance; proves stylometry exists |
| **v2: Stylometry Pipeline** | 24 Stylometry Signatures + 70k Multi-Scale N-grams + Dual Ensemble | `0.3615` (36.15%) | **`0.3410` (34.10%)** | First official submission (Ref: 59163159); verifies leak-free CV |
| **v3: Multi-Paradigm Blend** | Flat Dual + Hierarchical + LightGBM SVD | `0.3634` (36.34%) | — | 3-way hybrid tabular ensemble |
| **v4: 4-Way Multi-Paradigm Blend** | DeBERTa-v3 LoRA v1 + Flat Dual + Hierarchical + LightGBM | `0.3641` (36.41%) | — | Semantic deep learning integration |
| **v5: 5-Channel Forensic Stylometry** | Char + CharWB + WordShape + FunctionWord + Word + 47 Typography/Burstiness + Typo Gate | `0.3967` (39.67%) | **`0.3610` (36.10%)** | **+2.0% LB jump** (Ref: 59238337); topic-free shape/function & smart-quote/em-dash forensics |
| **v6: Deep Residual Stylometry MLP** | LayerNorm Residual MLP on Forensic SVD-280 + 47 Dense Metrics | `0.3782` (37.82%) | — | $+11.18\%$ gain over LightGBM (`0.2664`) via non-linear DL interactions |
| **v7: Multimodal DeBERTa-v3 v2** | DeBERTa-v3-small + LoRA + Weighted 4-Layer Attn Pool + 47 Forensic Fusion | `0.4042` (`0.3993` raw) | — | Fixed frozen `ContextPooler` bug (`0.1456 -> 0.4042`, $+25.86\%$ jump) |
| **v8: Phase 2 Geometric + Sibling Stack** | `0.45 Forensic v2 + 0.45 DeBERTa v2 + 0.10 ResMLP` + Sibling (`0.20`) + Sinkhorn (`0.20`) | **`0.4386` (43.86%)** *(Kaggle GPU: `0.4153`)* | **`0.4170` (41.70%)** | **+5.6% LB jump** (Ref: 59254064); offline Kaggle GPU pipeline |
| **v9: Phase 3 4-Way Multi-Arch Stack** | `0.35 Forensic v2 + 0.35 DeBERTa-v3 (Fixed LoRA) + 0.20 ModernBERT-base + 0.10 ResMLP` + Sibling + Sinkhorn | **`0.4219` (42.19%)** *(Kaggle GPU OOF)* | `0.4140` (Ref: `59337836`) | Fixed unfrozen-backbone + `kaiming_uniform_` LoRA (`DeBERTa: 0.357->0.388`); added `ModernBERT-base` (`+0.003` Geo gain) |
| **v10: Phase 4 Perplexity + Binoculars + DeBERTa-base** | `Qwen2.5-0.5B` Instruct & Base (36 NAP + Binoculars) + `DeBERTa-v3-base` (`86M`) + `LightGBM` + `Forensic v2` + `ResMLP` | **`0.4305` (43.05%)** *(Kaggle GPU OOF)* | **`0.4250` (42.50%)** | **+1.1% LB over v9** (Ref: `59391734`); generative token perplexity, surprisal slope, Top-k ranks & Binoculars ratios + GBDT |

### 2.5 The "Prediction Cannibalism" Discovery
In evaluating our baseline Out-Of-Fold predictions, we uncovered the key mathematical bottleneck of the competition:
* High-confidence, distinct models (`gemini-3.1-pro-preview`, `claude-opus-5`, `gpt-6-astra`) are predicted $>200$ times (true count is 150).
* Subtle sibling models (`claude-fable-5`, `gpt-5.6-sol`) are only predicted $50\text{--}80$ times.
* Because Balanced Accuracy averages recall across each class, over-predicting dominant models severely penalizes overall score. This discovery naturally motivates **Phase 2 (Deep Learning & Transformers)**.

---

## 3. Phase 2: Advanced Competitive Deep Learning (Climbing to the Top 10%)

To advance beyond the $0.36$ baseline toward the top of the Kaggle leaderboard ($0.45\text{--}0.55+$), we transition to modern Deep Learning architectures from **Chapter 4 (Attention, Transformers, and Foundation Models)**.

```
                   ┌────────────────────────────────────────┐
                   │           Input Text Passage           │
                   └───────────────────┬────────────────────┘
                                       │
            ┌──────────────────────────┴──────────────────────────┐
            ▼                                                     ▼
┌───────────────────────────────┐             ┌───────────────────────────────┐
│     DeBERTa-v3 Backbone       │             │    Open-Weight Perplexity     │
│   (Disentangled Attention)    │             │   (Token Log-Likelihood)      │
│   + LoRA Adapters (r=8)       │             │   (Qwen2.5, GLM-4 offline)    │
└───────────────┬───────────────┘             └───────────────┬───────────────┘
                │                                             │
                └──────────────────────┬──────────────────────┘
                                       ▼
                       ┌───────────────────────────────┐
                       │    Multi-Paradigm Late Fusion │
                       │    (Transformer + Stylometry) │
                       └───────────────┬───────────────┘
                                       ▼
                       ┌───────────────────────────────┐
                       │   Calibrated 18-Class Preds   │
                       │     (submission.parquet)      │
                       └───────────────────────────────┘
```

### 3.1 Why DeBERTa-v3 is the Winning Architecture
Standard Transformers (BERT, RoBERTa) sum content embeddings and absolute position embeddings into a single vector. 
**DeBERTa-v3 (Decoding-enhanced BERT with Disentangled Attention)** separates every token into two separate vectors:
1. Content representation: $\mathbf{h}_i$
2. Relative position representation: $\mathbf{p}_{i|j}$

The attention weight $A_{i,j}$ between token $i$ and token $j$ is calculated across four disentangled terms:
$$A_{i,j} = \mathbf{h}_i \mathbf{h}_j^T + \mathbf{h}_i \mathbf{p}_{i|j}^T + \mathbf{p}_{j|i} \mathbf{h}_j^T + \mathbf{p}_{i|j} \mathbf{p}_{j|i}^T$$

**Academic Intuition for "Sir":** AI authorship attribution is fundamentally driven by syntax, rhetorical rhythm, and relative word distance rather than high-level topic semantics. DeBERTa's ability to measure relative syntactic dependencies without conflating them with word meaning makes it the most powerful text classifier in competitive NLP.

### 3.2 Parameter-Efficient Fine-Tuning (LoRA)
Instead of updating all 86M–304M parameters of DeBERTa (which causes catastrophic forgetting on small datasets and exceeds GPU memory limits), we inject trainable low-rank decomposition matrices into the multi-head attention projection layers:

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$

Where:
* $W_0 \in \mathbb{R}^{d \times k}$ is frozen (pre-trained weights).
* $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ are trainable adapter matrices with rank $r \ll d$ (we set $r=8, \alpha=16$).
* Trainable parameters are reduced by **$>98\%$**, enabling 5-fold training in under 25 minutes on Kaggle's free GPU without crashing memory.

### 3.3 The "Secret Weapon": Neural Token Perplexity Features
In top Kaggle authorship solutions, teams extract **Token Log-Likelihoods** using open-weight foundation models:
* Given passage $x = (t_1, t_2, \dots, t_N)$, compute the sequence cross-entropy loss under an open model (e.g. `Qwen2.5-Coder-1.5B` or `GLM-Edge`):
  $$\mathcal{L}_{\text{model}}(x) = -\frac{1}{N} \sum_{i=1}^N \log P(t_i \mid t_1, \dots, t_{i-1})$$
* **The Mathematical Principle:** An LLM always exhibits systematically lower perplexity (lower loss) on text generated by its own model family, creating an invariant continuous feature that cuts straight through intrafamily confusion.

### 3.4 Multi-Paradigm Late Fusion
We ensemble predictions by taking a weighted convex combination of the normalized probabilities:
$$\mathbf{P}_{\text{final}} = w_1 \mathbf{P}_{\text{DeBERTa}} + w_2 \mathbf{P}_{\text{Stylometry}} + w_3 \mathbf{P}_{\text{Perplexity}}$$

---

## 4. Conceptual Deep Learning Mastery ("Learn What We Build")

To satisfy the grading criteria and course outcomes (CO1–CO5), every team member must understand these 4 core concepts:

### 4.1 Cross-Entropy with Label Smoothing
Standard cross-entropy forces the network to output $1.0$ for the target class and $0.0$ for all others, leading to overconfident activations:
$$\mathcal{L}_{\text{CE}} = -\sum_{k=1}^{18} y_k \log(\hat{p}_k)$$
Under Label Smoothing ($\epsilon = 0.1$), the target distribution is relaxed:
$$y_k^{\text{smooth}} = (1 - \epsilon) y_k + \frac{\epsilon}{18}$$
* **Why it matters:** Sibling models (like `gpt-5.6-luna` vs `gpt-5.6-sol`) share identical pre-training data. Forcing 100% confidence causes extreme gradient penalties on ambiguous text. Label smoothing acts as a structural regularizer.

### 4.2 Learning Rate Scheduling: Cosine Annealing with Warmup
* For the first 10% of training steps, the learning rate increases linearly from $0$ to $\eta_{\max} = 2 \times 10^{-5}$ (preventing large early gradients from destroying pre-trained weights).
* It then decays following a half-cosine curve:
  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T}\pi\right)\right)$$

### 4.3 Temperature Scaling for Calibration
To mitigate prediction cannibalism before taking the argmax, we calibrate the logits $z$ with a temperature vector or class priors:
$$\hat{p}_k = \frac{\exp(z_k / T_k)}{\sum_j \exp(z_j / T_j)}$$

---

## 5. Automated Kaggle CLI Setup & Submission Protocol

### 5.1 Setting Up Kaggle CLI Authentication
To automate downloading datasets and pushing code notebooks directly from your terminal:

#### Option A: Kaggle API Token (`kaggle.json`)
1. Go to your Kaggle Account Settings: [https://www.kaggle.com/settings](https://www.kaggle.com/settings).
2. Scroll to the **API** section and click **"Create New Token"**. This downloads `kaggle.json`.
3. Place `kaggle.json` in the default directory:
   * **Windows:** `C:\Users\<YourUsername>\.kaggle\kaggle.json`
   * **Linux/Mac:** `~/.kaggle/kaggle.json`
4. Verify authentication in your terminal:
   ```bash
   kaggle competitions list
   ```

#### Option B: Environment Variable (Turnkey)
Open PowerShell or your terminal and export your token:
```powershell
$env:KAGGLE_API_TOKEN="your_token_here"
```

### 5.2 Pulling Competition Data
From your repository root:
```bash
kaggle competitions download -c name-that-llm -p data/
# Extract files if zipped
tar -xf data/name-that-llm.zip -C data/
```

### 5.3 The "1 Submission Per Teammate" Rule ⚠️
* Kaggle limits every team to **5 submissions per calendar day**.
* **Team Policy:** Each teammate gets **exactly ONE official Kaggle submission per day**.
* **Pre-submission Gate:** Never burn a daily submission on an unverified idea. You may only submit if your local 5-fold `GroupKFold` Balanced Accuracy exceeds the current team best score.

### 5.4 Kaggle Offline Submission Protocol
Because this is a Code Competition:
1. Kaggle runs your notebook with **INTERNET DISABLED**.
2. All libraries (`transformers`, `peft`) must either use pre-installed packages or be attached as an offline Kaggle Dataset.
3. Your notebook must read `/kaggle/input/competitions/name-that-llm/test.csv`.
4. Your notebook must write `./submission.parquet` directly to the working directory:
   ```python
   submission = pd.DataFrame({'id': test_df['id'], 'model': predictions})
   submission.to_parquet('submission.parquet', index=False)
   ```
5. We have already built and verified this turnkey pipeline in `notebooks/submission_pipeline.ipynb`.

---

## 6. The "Explain to Sir" Defense Cheat Sheet (Viva & Reviews)

Use these exact technical responses when your professor or lab examiner questions your methodology:

#### Q1: "Why did you use GroupKFold on prompt_id instead of standard StratifiedKFold?"
> *"Sir, in this dataset, all 18 candidate LLMs generated responses to a fixed set of 150 prompt topics. The private test set consists entirely of unseen prompts. If we used standard StratifiedKFold, passages answering the exact same prompt would appear in both training and validation folds. The model would simply memorize prompt topics (e.g. associating 'quantum computing' with a specific model) rather than learning true authorship stylometry. GroupKFold on `prompt_id` strictly isolates prompt topics, guaranteeing zero leakage and perfectly mirroring the real-world test evaluation."*

#### Q2: "Why is Balanced Accuracy used instead of standard Classification Accuracy?"
> *"Sir, Balanced Accuracy calculates the unweighted macro-average of recall across all 18 classes: $\frac{1}{18}\sum \text{Recall}_k$. In standard accuracy, a model can inflate its score by consistently guessing the most frequent or confident classes. Balanced Accuracy treats every single model with equal mathematical importance, heavily penalizing models that ignore difficult or subtle classes."*

#### Q3: "Why did you choose DeBERTa-v3 over standard BERT or RoBERTa?"
> *"Sir, standard BERT sums token embeddings with absolute position embeddings. DeBERTa-v3 uses Disentangled Relative Positional Attention, representing each word's semantic content and its relative syntactic position as separate vectors. Because AI authorship attribution depends heavily on sentence structure, punctuation cadence, and grammatical rhythm rather than high-level semantics, DeBERTa's disentangled attention captures author-specific syntactic style far better than BERT."*

#### Q4: "Why use LoRA (Low-Rank Adaptation) instead of full fine-tuning?"
> *"Sir, full fine-tuning of large transformer backbones on small datasets (2,699 samples) leads to catastrophic forgetting and severe overfitting. LoRA freezes the pre-trained weights $W_0$ and injects low-rank trainable decomposition matrices $W = W_0 + \frac{\alpha}{r}BA$ into the attention projections. With $r=8$, we reduce trainable parameters by over 98%, preserving the model's rich foundational language capabilities while adapting it to authorship stylometry under strict GPU memory limits."*

#### Q5: "What did your baseline teach you before moving to deep learning?"
> *"Sir, our linear stylometry baseline achieved 36.34% Balanced Accuracy (over 6.5× better than random chance), proving that LLMs have distinct invariant punctuation and lexical fingerprints—for example, OpenAI models average $>1.2$ colons per 1,000 characters compared to $\sim 0.25$ for Gemini. However, the baseline revealed a 'prediction cannibalism' bottleneck where confident models overshadowed subtle siblings. This motivated our deep learning approach using transformer representations and late fusion."*

---

## 7. Action Checklist for Each Teammate

- [ ] **Step 1:** Clone the GitHub repository: `git clone https://github.com/saroshkumar-ops/Name-that-LLM.git`
- [ ] **Step 2:** Place dataset files into `data/` (`train.csv`, `test.csv`, `sample_submission.parquet`).
- [ ] **Step 3:** Authenticate Kaggle CLI via `kaggle.json` or `$env:KAGGLE_API_TOKEN`.
- [ ] **Step 4:** Reproduce the local baseline: `python src/train_fe.py` (Verify Balanced Acc $\approx 0.3615$).
- [ ] **Step 5:** Upload `notebooks/submission_pipeline.ipynb` to Kaggle, run Commit, and make your single daily submission to verify leaderboard ranking.
- [ ] **Step 6:** Begin Phase 2 Deep Learning experimentation (DeBERTa-v3 / LoRA fine-tuning).
