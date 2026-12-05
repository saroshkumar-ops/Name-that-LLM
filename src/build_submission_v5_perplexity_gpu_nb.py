import json
import os

with open("src/build_submission_v3_gpu_nb.py", "r", encoding="utf-8") as f:
    v3_ns = {}
    exec(f.read(), v3_ns)

v3_cells = v3_ns["cells"]

# Cell 0: Markdown Overview
cell_0 = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# Name That LLM — Phase 4: Neural Perplexity + Binoculars + DeBERTa-v3-base + LightGBM + Forensics\n",
        "### Self-Contained Offline GPU Submission Notebook\n",
        "1. **Neural Token Perplexity & Binoculars Cross-Perplexity (`Qwen2.5-0.5B-Instruct` & `Qwen2.5-0.5B-Base`):** Extracts 36 generative log-likelihood, entropy, surprisal-slope, top-k rank-histogram (Top-1/5/20/100), and Instruct-vs-Base Binoculars ratio features.\n",
        "2. **5-Channel Forensic + Perplexity Linear Mix + Typographic Gate:** `char`, `char_wb`, `word_shape`, `function_words`, `word` + 83 dense (47 stylometric + 36 NAP perplexity) features + Within-Lab Sibling Specialists.\n",
        "3. **LightGBM Multi-Class GBDT:** Non-linear threshold splits on 83 Forensic+NAP features + `TruncatedSVD-160`.\n",
        "4. **Deep Residual Stylometry + Perplexity MLP:** 3-seed `LayerNorm + GELU + Residual` network on `SVD-280` + 83 dense features.\n",
        "5. **Multimodal `DeBERTa-v3-base` (`86M`, Fixed `kaiming_uniform_` LoRA `r=16`):** Frozen backbone + 4-Layer Weighted Attention Pooling + 83 dense Forensic/NAP feature fusion.\n",
        "6. **4-Paradigm Geometric Fusion + Sibling Refinement + Sinkhorn Marginal Balancing.**"
    ]
}

# Cell 1: Imports, Data & Offline Model Path Resolution
cell_1_src = "".join(v3_cells[1]["source"])
cell_1_src = cell_1_src.replace(
    "import os, re, time, math, pathlib",
    "import os, re, gc, time, math, pathlib\nos.environ['TORCH_COMPILE_DISABLE'] = '1'\nos.environ['TOKENIZERS_PARALLELISM'] = 'false'\nimport torch.nn.functional as F\nimport lightgbm as lgb"
)
cell_1_src = cell_1_src.replace(
    "from transformers import AutoTokenizer, AutoModel, AutoConfig, get_cosine_schedule_with_warmup",
    "from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoConfig, get_cosine_schedule_with_warmup"
)
cell_1_src = cell_1_src.replace(
    "DEBERTA_PATH = resolve_deberta_path()",
    """def resolve_kaggle_model(keywords, fallback):
    kaggle_input = pathlib.Path('/kaggle/input')
    if kaggle_input.exists():
        for cfg in kaggle_input.rglob('config.json'):
            s = str(cfg).lower()
            if any(k in s for k in keywords) and ((cfg.parent / 'model.safetensors').exists() or (cfg.parent / 'pytorch_model.bin').exists()):
                return str(cfg.parent)
    return fallback

DEBERTA_PATH = resolve_kaggle_model(['deberta-v3-base', 'debertav3base'], 'microsoft/deberta-v3-base')
QWEN_INST_PATH = resolve_kaggle_model(['qwen25-0p5b-instruct', 'qwen2.5-0.5b-instruct'], 'Qwen/Qwen2.5-0.5B-Instruct')
QWEN_BASE_PATH = resolve_kaggle_model(['qwen25-0p5b-base', 'qwen2.5-0.5b-base'], 'Qwen/Qwen2.5-0.5B-Base')"""
)
cell_1_src = cell_1_src.replace(
    "print(f'Data: {DATA_DIR} ({len(train_df):,} train, {len(test_df):,} test) | DeBERTa: {DEBERTA_PATH}')",
    "print(f'Data: {DATA_DIR} ({len(train_df):,} train, {len(test_df):,} test)')\nprint(f'DeBERTa-base: {DEBERTA_PATH}')\nprint(f'Qwen-Inst   : {QWEN_INST_PATH}')\nprint(f'Qwen-Base   : {QWEN_BASE_PATH}')"
)
cell_1 = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_1_src]}

# Cell 2: Forensic Stylometry v2 (47 dense features)
cell_2 = v3_cells[2]

# Cell 3: Sinkhorn + Typo Gate + Sibling Refinement
cell_3 = v3_cells[3]

# Cell 4 (NEW): Neural Token Perplexity + Binoculars Cross-Perplexity Extraction
cell_4_nap = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# STAGE 0: Neural Token Perplexity & Binoculars Cross-Perplexity (Qwen2.5-0.5B Instruct + Base)\n",
        "USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()\n",
        "AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16\n",
        "\n",
        "@torch.no_grad()\n",
        "def extract_causal_lm_stats(texts, model_path, prefix, batch_size=4, max_len=384):\n",
        "    t0 = time.time()\n",
        "    tok = AutoTokenizer.from_pretrained(model_path)\n",
        "    if tok.pad_token is None:\n",
        "        tok.pad_token = tok.eos_token\n",
        "    lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=AMP_DTYPE).to(DEVICE)\n",
        "    lm.eval()\n",
        "\n",
        "    rows = []\n",
        "    text_list = [str(t) for t in texts]\n",
        "    for i in range(0, len(text_list), batch_size):\n",
        "        batch_txt = text_list[i:i + batch_size]\n",
        "        enc = tok(batch_txt, truncation=True, max_length=max_len, padding=True, return_tensors='pt')\n",
        "        input_ids = enc['input_ids'].to(DEVICE)\n",
        "        attn_mask = enc['attention_mask'].to(DEVICE)\n",
        "        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):\n",
        "            raw_logits = lm(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :]\n",
        "        targets = input_ids[:, 1:]\n",
        "        valid = attn_mask[:, 1:].bool()\n",
        "\n",
        "        for b in range(len(batch_txt)):\n",
        "            m = valid[b]\n",
        "            if m.sum().item() < 4:\n",
        "                rows.append([0.0] * 15)\n",
        "                continue\n",
        "            row_logits = raw_logits[b, m].float()\n",
        "            row_targets = targets[b, m]\n",
        "            log_probs = F.log_softmax(row_logits, dim=-1)\n",
        "            probs = log_probs.exp()\n",
        "            entropy = -(probs * log_probs).sum(dim=-1)\n",
        "            tok_logp = log_probs.gather(dim=-1, index=row_targets.unsqueeze(-1)).squeeze(-1)\n",
        "            nll = -tok_logp\n",
        "            top100_vals = torch.topk(log_probs, k=100, dim=-1).values\n",
        "            t1_hit = (tok_logp >= top100_vals[:, 0] - 1e-6).float()\n",
        "            t5_hit = (tok_logp >= top100_vals[:, 4] - 1e-6).float()\n",
        "            t20_hit = (tok_logp >= top100_vals[:, 19] - 1e-6).float()\n",
        "            t100_hit = (tok_logp >= top100_vals[:, 99] - 1e-6).float()\n",
        "\n",
        "            v_nll = nll.cpu().numpy()\n",
        "            v_ent = entropy.cpu().numpy()\n",
        "            gap = v_nll - v_ent\n",
        "            n_tok = len(v_nll)\n",
        "            k_edge = min(32, max(4, n_tok // 3))\n",
        "            nll_head = float(v_nll[:k_edge].mean())\n",
        "            nll_tail = float(v_nll[-k_edge:].mean())\n",
        "            rows.append([\n",
        "                float(v_nll.mean()),\n",
        "                float(v_nll.std()),\n",
        "                float(np.median(v_nll)),\n",
        "                float(np.percentile(v_nll, 10)),\n",
        "                float(np.percentile(v_nll, 90)),\n",
        "                float(v_ent.mean()),\n",
        "                float(v_ent.std()),\n",
        "                float(gap.mean()),\n",
        "                nll_head,\n",
        "                nll_tail,\n",
        "                nll_tail - nll_head,\n",
        "                float(t1_hit.mean().item()),\n",
        "                float(t5_hit.mean().item()),\n",
        "                float(t20_hit.mean().item()),\n",
        "                float(t100_hit.mean().item()),\n",
        "            ])\n",
        "        del raw_logits\n",
        "    del lm, tok; gc.collect(); torch.cuda.empty_cache()\n",
        "    cols = [\n",
        "        f'{prefix}_nll_mean', f'{prefix}_nll_std', f'{prefix}_nll_med', f'{prefix}_nll_p10', f'{prefix}_nll_p90',\n",
        "        f'{prefix}_ent_mean', f'{prefix}_ent_std', f'{prefix}_gap_mean',\n",
        "        f'{prefix}_nll_head', f'{prefix}_nll_tail', f'{prefix}_nll_slope',\n",
        "        f'{prefix}_top1', f'{prefix}_top5', f'{prefix}_top20', f'{prefix}_top100',\n",
        "    ]\n",
        "    print(f'Extracted {len(cols)} {prefix} perplexity features for {len(text_list)} texts in {time.time()-t0:.1f}s')\n",
        "    return pd.DataFrame(rows, columns=cols)\n",
        "\n",
        "def build_nap_and_binoculars(texts):\n",
        "    df_inst = extract_causal_lm_stats(texts, QWEN_INST_PATH, 'qwen_inst')\n",
        "    df_base = extract_causal_lm_stats(texts, QWEN_BASE_PATH, 'qwen_base')\n",
        "    df = pd.concat([df_inst, df_base], axis=1)\n",
        "    eps = 1e-4\n",
        "    df['bino_nll_ratio'] = df['qwen_inst_nll_mean'] / (df['qwen_base_nll_mean'] + eps)\n",
        "    df['bino_nll_diff'] = df['qwen_inst_nll_mean'] - df['qwen_base_nll_mean']\n",
        "    df['bino_ent_ratio'] = df['qwen_inst_ent_mean'] / (df['qwen_base_ent_mean'] + eps)\n",
        "    df['bino_top1_diff'] = df['qwen_inst_top1'] - df['qwen_base_top1']\n",
        "    df['bino_top5_diff'] = df['qwen_inst_top5'] - df['qwen_base_top5']\n",
        "    df['bino_gap_diff'] = df['qwen_inst_gap_mean'] - df['qwen_base_gap_mean']\n",
        "    return df.fillna(0.0)\n",
        "\n",
        "all_nap = build_nap_and_binoculars(pd.concat([train_df['text'], test_df['text']], ignore_index=True))\n",
        "tr_nap = all_nap.iloc[:len(train_df)].reset_index(drop=True)\n",
        "te_nap = all_nap.iloc[len(train_df):].reset_index(drop=True)\n",
        "print(f'NAP + Binoculars shape: train={tr_nap.shape}, test={te_nap.shape}')"
    ]
}

# Cell 5: Forensic v2 + NAP + Sibling + LightGBM + ResMLP
cell_5_src = "".join(v3_cells[4]["source"])
cell_5_src = cell_5_src.replace(
    "tr_dense = extract_forensic_stylometry_features(train_df)\nte_dense = extract_forensic_stylometry_features(test_df)",
    "tr_dense = pd.concat([extract_forensic_stylometry_features(train_df), tr_nap], axis=1)\nte_dense = pd.concat([extract_forensic_stylometry_features(test_df), te_nap], axis=1)"
)
cell_5_src = cell_5_src.replace(
    "oof_mlp = np.zeros((len(train_df), 18))\ntest_mlp = np.zeros((len(test_df), 18))",
    "oof_mlp = np.zeros((len(train_df), 18))\ntest_mlp = np.zeros((len(test_df), 18))\noof_lgb = np.zeros((len(train_df), 18))\ntest_lgb = np.zeros((len(test_df), 18))"
)
cell_5_src = cell_5_src.replace(
    "    # 3. Deep Residual Stylometry MLP (SVD-280 + 47 Dense Forensics)\n",
    """    # 2B. LightGBM Multi-Class GBDT (SVD-160 + 83 Forensic & NAP Perplexity Features)
    svd_lgb = TruncatedSVD(n_components=160, random_state=42+fold)
    L_tr = np.hstack([svd_lgb.fit_transform(X_tr_sp), d_tr_raw]).astype(np.float32)
    L_va = np.hstack([svd_lgb.transform(X_va_sp), d_va_raw]).astype(np.float32)
    L_te = np.hstack([svd_lgb.transform(X_te_sp), d_te_raw]).astype(np.float32)
    gbm = lgb.LGBMClassifier(
        objective='multiclass', num_class=18, class_weight='balanced',
        n_estimators=600, learning_rate=0.04, num_leaves=23, max_depth=6,
        colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42+fold, n_jobs=-1, verbose=-1
    )
    gbm.fit(L_tr, y_tr, eval_set=[(L_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[va_idx] = gbm.predict_proba(L_va)
    test_lgb += gbm.predict_proba(L_te) / 5.0

    # 3. Deep Residual Stylometry + Perplexity MLP (SVD-280 + 83 Dense Forensics & NAP)
"""
)
cell_5_src = cell_5_src.replace(
    "print(f'[Fold {fold}] Forensic: {balanced_accuracy_score(y_va, oof_forensic[va_idx].argmax(1)):.4f} | ResMLP: {balanced_accuracy_score(y_va, oof_mlp[va_idx].argmax(1)):.4f}')",
    "print(f'[Fold {fold}] Forensic: {balanced_accuracy_score(y_va, oof_forensic[va_idx].argmax(1)):.4f} | LGBM: {balanced_accuracy_score(y_va, oof_lgb[va_idx].argmax(1)):.4f} | ResMLP: {balanced_accuracy_score(y_va, oof_mlp[va_idx].argmax(1)):.4f}')"
)
cell_5_src = cell_5_src.replace(
    "print(f'Track A+C Complete in {time.time()-t_start:.1f}s | Forensic OOF: {balanced_accuracy_score(y, oof_forensic.argmax(1)):.5f} | ResMLP OOF: {balanced_accuracy_score(y, oof_mlp.argmax(1)):.5f}')",
    "print(f'Tabular Track Complete in {time.time()-t_start:.1f}s | Forensic OOF: {balanced_accuracy_score(y, oof_forensic.argmax(1)):.5f} | LGBM OOF: {balanced_accuracy_score(y, oof_lgb.argmax(1)):.5f} | ResMLP OOF: {balanced_accuracy_score(y, oof_mlp.argmax(1)):.5f}')"
)
cell_5_tabular = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_5_src]}

# Cell 6: Fixed LoRALinear Multimodal DeBERTa-v3-base (86M + 83 Dense Features)
cell_6_src = "".join(v3_cells[5]["source"])
cell_6_src = cell_6_src.replace(
    "        self.lora_A = nn.Parameter(torch.randn(base.in_features, r) * (1.0 / math.sqrt(r)))",
    "        self.lora_A = nn.Parameter(torch.empty(base.in_features, r))\n        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))"
)
cell_6_src = cell_6_src.replace(
    "        inject_lora(self.backbone, r=lora_r, alpha=lora_r * 2)",
    "        for p in self.backbone.parameters(): p.requires_grad = False\n        inject_lora(self.backbone, r=lora_r, alpha=lora_r * 2)"
)
cell_6_src = cell_6_src.replace(
    "BATCH_SIZE = 16 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 8e9) else 6\nGRAD_ACCUM = max(1, 16 // BATCH_SIZE)\nEPOCHS = int(os.environ.get('NTL_EPOCHS', '6'))",
    "BATCH_SIZE = 8 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 8e9) else 4\nGRAD_ACCUM = max(1, 16 // BATCH_SIZE)\nEPOCHS = int(os.environ.get('NTL_EPOCHS', '6'))"
)
cell_6_src = cell_6_src.replace(
    "    model = ForensicDeBERTaClassifier(DEBERTA_PATH, dense_dim=dense_dim, num_classes=18, lora_r=16).to(DEVICE)",
    "    model = ForensicDeBERTaClassifier(DEBERTA_PATH, dense_dim=dense_dim, num_classes=18, lora_r=16).to(DEVICE)\n    if fold == 1:\n        tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)\n        tot_p = sum(p.numel() for p in model.parameters())\n        print(f'DeBERTa-base Trainable Params: {tr_p:,} / {tot_p:,} ({100.0*tr_p/tot_p:.2f}%)')"
)
cell_6_src = cell_6_src.replace(
    "opt = torch.optim.AdamW([{'params': bb_params, 'lr': 3e-4}, {'params': hd_params, 'lr': 1e-3}], weight_decay=0.01)",
    "opt = torch.optim.AdamW([{'params': bb_params, 'lr': 2.5e-4}, {'params': hd_params, 'lr': 8e-4}], weight_decay=0.01)"
)
cell_6_src = cell_6_src.replace(
    "    del model, opt, sched; torch.cuda.empty_cache()",
    "    del model, opt, sched; gc.collect(); torch.cuda.empty_cache()"
)
cell_6_deberta = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_6_src]}

# Cell 7: 4-Paradigm Geometric Fusion + Sibling Refinement + Sinkhorn
cell_7_fusion = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# STAGE 4: 4-Paradigm Geometric Fusion (Forensic + LightGBM + ResMLP + DeBERTa-base) + Sibling + Sinkhorn\n",
        "def geo_fusion(probs_list, weights):\n",
        "    log_p = sum(w * np.log(np.clip(p, 1e-12, 1.0)) for w, p in zip(weights, probs_list))\n",
        "    log_p -= log_p.max(axis=1, keepdims=True)\n",
        "    out = np.exp(log_p)\n",
        "    return out / out.sum(axis=1, keepdims=True)\n",
        "\n",
        "weight_grid = [\n",
        "    ('Balanced-4Way (0.30/0.15/0.10/0.45)', (0.30, 0.15, 0.10, 0.45)),\n",
        "    ('DeBERTa-Lead (0.25/0.15/0.10/0.50)',  (0.25, 0.15, 0.10, 0.50)),\n",
        "    ('Tabular-Lead (0.35/0.20/0.10/0.35)',  (0.35, 0.20, 0.10, 0.35)),\n",
        "]\n",
        "best_name, best_w, best_geo_acc, oof_geo, test_geo = None, None, -1.0, None, None\n",
        "for name, w in weight_grid:\n",
        "    og = geo_fusion([oof_forensic, oof_lgb, oof_mlp, oof_deberta], w)\n",
        "    acc = balanced_accuracy_score(y, og.argmax(1))\n",
        "    print(f'Candidate {name}: OOF = {acc:.5f}')\n",
        "    if acc > best_geo_acc:\n",
        "        best_name, best_w, best_geo_acc = name, w, acc\n",
        "        oof_geo = og\n",
        "        test_geo = geo_fusion([test_forensic, test_lgb, test_mlp, test_deberta], w)\n",
        "\n",
        "oof_ref = apply_sibling_refinement(oof_geo, oof_sibling, beta=0.20)\n",
        "test_ref = apply_sibling_refinement(test_geo, test_sibling, beta=0.20)\n",
        "\n",
        "oof_final = sinkhorn_balance(oof_ref, alpha=0.20)\n",
        "test_final = sinkhorn_balance(test_ref, alpha=0.20)\n",
        "\n",
        "print('=' * 70)\n",
        "print(f'Forensic + NAP Linear OOF  : {balanced_accuracy_score(y, oof_forensic.argmax(1)):.5f}')\n",
        "print(f'LightGBM (NAP+SVD) OOF     : {balanced_accuracy_score(y, oof_lgb.argmax(1)):.5f}')\n",
        "print(f'ResMLP (NAP+SVD) OOF       : {balanced_accuracy_score(y, oof_mlp.argmax(1)):.5f}')\n",
        "print(f'DeBERTa-v3-base OOF        : {balanced_accuracy_score(y, oof_deberta.argmax(1)):.5f}')\n",
        "print(f'Selected Geo ({best_name}): {best_geo_acc:.5f}')\n",
        "print(f'Final (+Sibling+Sinkhorn)  : {balanced_accuracy_score(y, oof_final.argmax(1)):.5f}')\n",
        "print('=' * 70)\n",
        "\n",
        "preds = [ID_TO_LABEL[i] for i in test_final.argmax(1)]\n",
        "sub = pd.DataFrame({'id': test_df['id'], 'model': preds})\n",
        "sub.to_parquet('submission.parquet', index=False)\n",
        "assert len(sub) == len(test_df) and list(sub.columns) == ['id', 'model'] and sub['model'].isin(TARGET_MODELS).all()\n",
        "print('Saved submission.parquet successfully!')\n",
        "print(sub.head())"
    ]
}

nb = {
    "cells": [cell_0, cell_1, cell_2, cell_3, cell_4_nap, cell_5_tabular, cell_6_deberta, cell_7_fusion],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

os.makedirs("notebooks/v5_perplexity_gpu", exist_ok=True)
with open("notebooks/submission_pipeline_v5_gpu.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open("notebooks/v5_perplexity_gpu/submission_pipeline_v5_gpu.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

meta = {
    "id": "saroshkumar2006/name-that-llm-v5-perplexity-deberta",
    "title": "Name That LLM v5 Perplexity DeBERTa",
    "code_file": "submission_pipeline_v5_gpu.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "dataset_sources": [
        "paolorechia/deberta-v3-base",
        "nguyenduongtrong/qwen25-0p5b-instruct",
        "nguyenduongtrong/qwen25-0p5b-base"
    ],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
    "model_sources": []
}
with open("notebooks/v5_perplexity_gpu/kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("Built notebooks/submission_pipeline_v5_gpu.ipynb and Kaggle metadata!")
