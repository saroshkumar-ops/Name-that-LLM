import json
import os

# Read cells 0..4 from build_submission_v3_gpu_nb.py so we reuse the exact tested Forensic/MLP/Sibling code
# while fixing LoRALinear kaiming_uniform_ init and adding ModernBERT-base as Paradigm 4.
with open("src/build_submission_v3_gpu_nb.py", "r", encoding="utf-8") as f:
    v3_ns = {}
    exec(f.read(), v3_ns)

v3_cells = v3_ns["cells"]

# Update markdown cell (cell 0)
cell_0 = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# Name That LLM — Phase 3: 4-Way Multi-Architecture Ensemble (ModernBERT-base + DeBERTa-v3 + 5-Channel Forensics + ResMLP)\n",
        "### Self-Contained Offline GPU Submission Notebook\n",
        "1. **Paradigm 1 — 5-Channel Forensic Linear Ensemble (`0.3967 CV`):** `char` (2–5), `char_wb` (3–5), `word_shape` (1–3), `function_words` (1–3), `word` (1–2) + 47 dense typography/burstiness features + Fold-Safe Bayes Typographic Gate.\n",
        "2. **Paradigm 2 — Deep Residual Stylometry MLP (`0.3782 CV`):** Multi-seed `LayerNorm + GELU + Residual` MLP over `TruncatedSVD-280` + 47 forensic features.\n",
        "3. **Paradigm 3 — Multimodal `ForensicDeBERTaClassifier` (Fixed `LoRALinear`):** `microsoft/deberta-v3-small` (SentencePiece + Disentangled Relative Attention) + `kaiming_uniform_` LoRA (`r=16`) + 4-Layer Attention Pooling + 47 Forensics.\n",
        "4. **Paradigm 4 — Multimodal `ForensicModernBERTClassifier` (NEW):** `answerdotai/ModernBERT-base` (149M, BPE Tokenizer preserving whitespace/indentation + RoPE + GeGLU) + `kaiming_uniform_` LoRA (`Wqkv, Wo, Wi`) + 4-Layer Attention Pooling + 47 Forensics.\n",
        "5. **Fusion & Calibration:** Geometric log-probability fusion (`0.30 Forensic + 0.30 DeBERTa + 0.30 ModernBERT + 0.10 ResMLP`) $\\rightarrow$ Within-Lab Residual Sibling Refinement (`beta=0.20`) $\\rightarrow$ Sinkhorn Marginal Balancing (`alpha=0.20`)."
    ]
}

# Update setup cell (cell 1) to also resolve MODERNBERT_PATH and disable torch.compile
cell_1_src = "".join(v3_cells[1]["source"])
cell_1_src = cell_1_src.replace(
    "import os, re, time, math, pathlib",
    "import os, re, gc, time, math, pathlib\nos.environ['TORCH_COMPILE_DISABLE'] = '1'\nos.environ['TOKENIZERS_PARALLELISM'] = 'false'"
)
cell_1_src = cell_1_src.replace(
    "DEBERTA_PATH = resolve_deberta_path()",
    """def resolve_modernbert_path():
    kaggle_input = pathlib.Path('/kaggle/input')
    if kaggle_input.exists():
        for cfg in kaggle_input.rglob('config.json'):
            if 'modernbert' in str(cfg).lower() and ((cfg.parent / 'model.safetensors').exists() or (cfg.parent / 'pytorch_model.bin').exists()):
                return str(cfg.parent)
    return 'answerdotai/ModernBERT-base'

DEBERTA_PATH = resolve_deberta_path()
MODERNBERT_PATH = resolve_modernbert_path()"""
)
cell_1_src = cell_1_src.replace(
    "print(f'Data: {DATA_DIR} ({len(train_df):,} train, {len(test_df):,} test) | DeBERTa: {DEBERTA_PATH}')",
    "print(f'Data: {DATA_DIR} ({len(train_df):,} train, {len(test_df):,} test) | DeBERTa: {DEBERTA_PATH} | ModernBERT: {MODERNBERT_PATH}')"
)
cell_1 = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_1_src]}

# Keep cells 2, 3, and 4 (features_v2, sinkhorn, Forensic + Sibling + ResMLP)
cell_2 = v3_cells[2]
cell_3 = v3_cells[3]
cell_4 = v3_cells[4]

# Fix LoRALinear initialization in v3_cells[5] (DeBERTa-v3) to kaiming_uniform_
cell_5_deberta_src = "".join(v3_cells[5]["source"])
cell_5_deberta_src = cell_5_deberta_src.replace(
    "        self.lora_A = nn.Parameter(torch.randn(base.in_features, r) * (1.0 / math.sqrt(r)))",
    "        self.lora_A = nn.Parameter(torch.empty(base.in_features, r))\n        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))"
)
cell_5_deberta_src = cell_5_deberta_src.replace(
    "        inject_lora(self.backbone, r=lora_r, alpha=lora_r * 2)",
    "        for p in self.backbone.parameters(): p.requires_grad = False\n        inject_lora(self.backbone, r=lora_r, alpha=lora_r * 2)"
)
cell_5_deberta_src = cell_5_deberta_src.replace(
    "    model = ForensicDeBERTaClassifier(DEBERTA_PATH, dense_dim=dense_dim, num_classes=18, lora_r=16).to(DEVICE)",
    "    model = ForensicDeBERTaClassifier(DEBERTA_PATH, dense_dim=dense_dim, num_classes=18, lora_r=16).to(DEVICE)\n    if fold == 1:\n        tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)\n        tot_p = sum(p.numel() for p in model.parameters())\n        print(f'DeBERTa Trainable Params: {tr_p:,} / {tot_p:,} ({100.0*tr_p/tot_p:.2f}%)')"
)
cell_5_deberta_src = cell_5_deberta_src.replace(
    "    del model, opt, sched; torch.cuda.empty_cache()",
    "    del model, opt, sched; gc.collect(); torch.cuda.empty_cache()"
)
cell_5_deberta = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_5_deberta_src]}

# New cell 5: Paradigm 4 — Multimodal ModernBERT-base (BPE + RoPE + GeGLU + LoRA + Forensics)
cell_5 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# STAGE 4: Multimodal ModernBERT-base Classifier (BPE + RoPE + GeGLU + Fixed LoRA)\n",
        "class ForensicModernBERTClassifier(nn.Module):\n",
        "    def __init__(self, model_path, dense_dim, num_classes=18, lora_r=16):\n",
        "        super().__init__()\n",
        "        cfg = AutoConfig.from_pretrained(model_path, output_hidden_states=True)\n",
        "        cfg._attn_implementation = 'sdpa'\n",
        "        self.backbone = AutoModel.from_pretrained(model_path, config=cfg).to(torch.float32)\n",
        "        for p in self.backbone.parameters(): p.requires_grad = False\n",
        "        inject_lora(self.backbone, targets=('Wqkv', 'Wo', 'Wi'), r=lora_r, alpha=lora_r * 2)\n",
        "        h = cfg.hidden_size\n",
        "        self.pooling = WeightedLayerAttentionPooling(h, num_layers=4)\n",
        "        self.text_norm = nn.LayerNorm(h * 2)\n",
        "        self.dense_proj = nn.Sequential(nn.LayerNorm(dense_dim), nn.Linear(dense_dim, 128), nn.GELU(), nn.Dropout(0.15))\n",
        "        self.classifier = nn.Sequential(nn.Dropout(0.20), nn.Linear(h * 2 + 128, 256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, num_classes))\n",
        "    def forward(self, input_ids, attention_mask, dense):\n",
        "        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)\n",
        "        tv = self.text_norm(self.pooling(out.hidden_states, attention_mask))\n",
        "        sv = self.dense_proj(dense)\n",
        "        return self.classifier(torch.cat([tv, sv], dim=-1))\n",
        "\n",
        "MB_BATCH = 8 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 8e9) else 4\n",
        "MB_ACCUM = max(1, 16 // MB_BATCH)\n",
        "MB_EPOCHS = int(os.environ.get('NTL_MB_EPOCHS', '6'))\n",
        "MB_MAXLEN = 384\n",
        "print(f'ModernBERT Config | AMP: {AMP_DTYPE} | Batch: {MB_BATCH} x {MB_ACCUM} | MaxLen: {MB_MAXLEN} | Epochs: {MB_EPOCHS}')\n",
        "\n",
        "mb_tokenizer = AutoTokenizer.from_pretrained(MODERNBERT_PATH)\n",
        "oof_modernbert = np.zeros((len(train_df), 18))\n",
        "test_modernbert = np.zeros((len(test_df), 18))\n",
        "\n",
        "for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):\n",
        "    f_t0 = time.time()\n",
        "    sc_d = StandardScaler()\n",
        "    d_tr = np.clip(sc_d.fit_transform(tr_dense.iloc[tr_idx]), -5.0, 5.0)\n",
        "    d_va = np.clip(sc_d.transform(tr_dense.iloc[va_idx]), -5.0, 5.0)\n",
        "    d_te = np.clip(sc_d.transform(te_dense), -5.0, 5.0)\n",
        "    tr_loader = DataLoader(MultimodalDataset(train_df['text'].iloc[tr_idx], d_tr, y[tr_idx], mb_tokenizer, max_len=MB_MAXLEN), batch_size=MB_BATCH, shuffle=True)\n",
        "    va_loader = DataLoader(MultimodalDataset(train_df['text'].iloc[va_idx], d_va, y[va_idx], mb_tokenizer, max_len=MB_MAXLEN), batch_size=MB_BATCH*2, shuffle=False)\n",
        "    te_loader = DataLoader(MultimodalDataset(test_df['text'], d_te, None, mb_tokenizer, max_len=MB_MAXLEN), batch_size=MB_BATCH*2, shuffle=False)\n",
        "\n",
        "    model = ForensicModernBERTClassifier(MODERNBERT_PATH, dense_dim=dense_dim, num_classes=18, lora_r=16).to(DEVICE)\n",
        "    if fold == 1:\n",
        "        tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)\n",
        "        tot_p = sum(p.numel() for p in model.parameters())\n",
        "        print(f'ModernBERT Trainable Params: {tr_p:,} / {tot_p:,} ({100.0*tr_p/tot_p:.2f}%)')\n",
        "    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]\n",
        "    hd_params = list(model.pooling.parameters()) + list(model.text_norm.parameters()) + list(model.dense_proj.parameters()) + list(model.classifier.parameters())\n",
        "    opt = torch.optim.AdamW([{'params': bb_params, 'lr': 3e-4}, {'params': hd_params, 'lr': 1e-3}], weight_decay=0.01)\n",
        "    tot_steps = math.ceil(len(tr_loader) / MB_ACCUM) * MB_EPOCHS\n",
        "    sched = get_cosine_schedule_with_warmup(opt, int(tot_steps * 0.1), tot_steps)\n",
        "    scaler = None if USE_BF16 else torch.amp.GradScaler('cuda')\n",
        "\n",
        "    best_acc, best_va, best_te = 0.0, None, None\n",
        "    for ep in range(1, MB_EPOCHS + 1):\n",
        "        model.train(); opt.zero_grad(); ep_loss = 0.0\n",
        "        for step, b in enumerate(tr_loader):\n",
        "            ids, msk, dns, lbl = b['input_ids'].to(DEVICE), b['attention_mask'].to(DEVICE), b['dense'].to(DEVICE), b['label'].to(DEVICE)\n",
        "            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):\n",
        "                loss = crit(model(ids, msk, dns).float(), lbl) / MB_ACCUM\n",
        "            if scaler:\n",
        "                scaler.scale(loss).backward()\n",
        "                if (step + 1) % MB_ACCUM == 0 or (step + 1) == len(tr_loader):\n",
        "                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n",
        "                    scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()\n",
        "            else:\n",
        "                loss.backward()\n",
        "                if (step + 1) % MB_ACCUM == 0 or (step + 1) == len(tr_loader):\n",
        "                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n",
        "                    opt.step(); sched.step(); opt.zero_grad()\n",
        "            ep_loss += loss.item() * MB_ACCUM\n",
        "\n",
        "        model.eval(); va_p = []\n",
        "        with torch.no_grad():\n",
        "            for b in va_loader:\n",
        "                with torch.amp.autocast('cuda', dtype=AMP_DTYPE):\n",
        "                    va_p.append(torch.softmax(model(b['input_ids'].to(DEVICE), b['attention_mask'].to(DEVICE), b['dense'].to(DEVICE)).float(), dim=1).cpu().numpy())\n",
        "        va_p = np.vstack(va_p)\n",
        "        acc = balanced_accuracy_score(y[va_idx], va_p.argmax(1))\n",
        "        if acc > best_acc:\n",
        "            best_acc, best_va = acc, va_p\n",
        "            te_p = []\n",
        "            with torch.no_grad():\n",
        "                for b in te_loader:\n",
        "                    with torch.amp.autocast('cuda', dtype=AMP_DTYPE):\n",
        "                        te_p.append(torch.softmax(model(b['input_ids'].to(DEVICE), b['attention_mask'].to(DEVICE), b['dense'].to(DEVICE)).float(), dim=1).cpu().numpy())\n",
        "            best_te = np.vstack(te_p)\n",
        "        print(f'  ModernBERT Fold {fold} Ep {ep}/{MB_EPOCHS} | Loss: {ep_loss/len(tr_loader):.4f} | Val Bal Acc: {acc:.5f}')\n",
        "    oof_modernbert[va_idx] = best_va; test_modernbert += best_te / 5.0\n",
        "    print(f'ModernBERT Fold {fold} complete in {time.time()-f_t0:.1f}s | Peak: {best_acc:.5f}')\n",
        "    del model, opt, sched; gc.collect(); torch.cuda.empty_cache()"
    ]
}

# New cell 6: 4-Way Geometric Fusion + Sibling Refinement + Sinkhorn Balancing
cell_6 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# STAGE 5: 4-Way Geometric Fusion + Sibling Refinement + Sinkhorn Calibration\n",
        "def geo_fusion_4way(probs_list, weights=(0.30, 0.30, 0.30, 0.10)):\n",
        "    log_p = sum(w * np.log(np.clip(p, 1e-12, 1.0)) for w, p in zip(weights, probs_list))\n",
        "    log_p -= log_p.max(axis=1, keepdims=True)\n",
        "    out = np.exp(log_p)\n",
        "    return out / out.sum(axis=1, keepdims=True)\n",
        "\n",
        "oof_3way = geo_fusion_4way([oof_forensic, oof_deberta, oof_mlp], weights=(0.45, 0.45, 0.10))\n",
        "test_3way = geo_fusion_4way([test_forensic, test_deberta, test_mlp], weights=(0.45, 0.45, 0.10))\n",
        "oof_4way_20 = geo_fusion_4way([oof_forensic, oof_deberta, oof_modernbert, oof_mlp], weights=(0.35, 0.35, 0.20, 0.10))\n",
        "test_4way_20 = geo_fusion_4way([test_forensic, test_deberta, test_modernbert, test_mlp], weights=(0.35, 0.35, 0.20, 0.10))\n",
        "oof_4way_30 = geo_fusion_4way([oof_forensic, oof_deberta, oof_modernbert, oof_mlp], weights=(0.30, 0.30, 0.30, 0.10))\n",
        "test_4way_30 = geo_fusion_4way([test_forensic, test_deberta, test_modernbert, test_mlp], weights=(0.30, 0.30, 0.30, 0.10))\n",
        "candidates = [('3-Way', oof_3way, test_3way), ('4-Way(20%)', oof_4way_20, test_4way_20), ('4-Way(30%)', oof_4way_30, test_4way_30)]\n",
        "best_name, oof_geo, test_geo = max(candidates, key=lambda x: balanced_accuracy_score(y, x[1].argmax(1)))\n",
        "print(f'Selected Blend: {best_name}')\n",
        "\n",
        "oof_ref = apply_sibling_refinement(oof_geo, oof_sibling, beta=0.20)\n",
        "test_ref = apply_sibling_refinement(test_geo, test_sibling, beta=0.20)\n",
        "\n",
        "oof_final = sinkhorn_balance(oof_ref, alpha=0.20)\n",
        "test_final = sinkhorn_balance(test_ref, alpha=0.20)\n",
        "\n",
        "print('=' * 70)\n",
        "print(f'Forensic v2 Standalone OOF   : {balanced_accuracy_score(y, oof_forensic.argmax(1)):.5f}')\n",
        "print(f'ResMLP Standalone OOF        : {balanced_accuracy_score(y, oof_mlp.argmax(1)):.5f}')\n",
        "print(f'DeBERTa-v3 Standalone OOF    : {balanced_accuracy_score(y, oof_deberta.argmax(1)):.5f}')\n",
        "print(f'ModernBERT-base Standalone   : {balanced_accuracy_score(y, oof_modernbert.argmax(1)):.5f}')\n",
        "print(f'3-Way Geo (No ModernBERT)    : {balanced_accuracy_score(y, oof_3way.argmax(1)):.5f}')\n",
        "print(f'4-Way Geo (+ModernBERT)      : {balanced_accuracy_score(y, oof_geo.argmax(1)):.5f}')\n",
        "print(f'Final (+Sibling+Sinkhorn)    : {balanced_accuracy_score(y, oof_final.argmax(1)):.5f}')\n",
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
    "cells": [cell_0, cell_1, cell_2, cell_3, cell_4, cell_5_deberta, cell_5, cell_6],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

os.makedirs("notebooks/v4_modernbert_gpu", exist_ok=True)
with open("notebooks/submission_pipeline_v4_gpu.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open("notebooks/v4_modernbert_gpu/submission_pipeline_v4_gpu.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

meta = {
    "id": "saroshkumar2006/name-that-llm-v4-modernbert-deberta-ensemble",
    "title": "Name That LLM v4 ModernBERT DeBERTa Ensemble",
    "code_file": "submission_pipeline_v4_gpu.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "dataset_sources": [
        "eric0045/microsoft-deberta-v3-small-local",
        "k1y0sh1/ntl-modernbert-base-hf"
    ],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
    "model_sources": []
}
with open("notebooks/v4_modernbert_gpu/kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("Built notebooks/submission_pipeline_v4_gpu.ipynb and Kaggle metadata!")
