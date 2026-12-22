"""
Phase A1 - PEFT / freezing ablation for Argus (Level 1 or Level 2).

Trains the SAME data under four regimes and reports trainable params, time and
validation metrics, so you can answer "how many params were frozen?" and build
the efficiency table your advisor asked for.

  full    - full fine-tune, all ~395M params trainable (your current setup, the baseline)
  frozen  - freeze the encoder, train only the classification head (linear probe)
  topk    - freeze all but the last k transformer layers (+ head)
  lora    - freeze the encoder, train LoRA adapters only (this is the mechanism for the
            model-coupling idea in Phase B)

Each regime is saved as a normal model folder with guard_config.json, so your existing
SafetyClassifier / fresh-test / sealed-set eval loads it with NO changes. (LoRA is merged
into the base before saving, so downstream code never needs peft.)

HOW TO RUN (inside your Kaggle notebook, after df_v7 / df_l2v4 are built):

    # Level 1 (prompt classifier)
    from phase_a1_peft import run_ablation, CFG_L1
    res_l1 = run_ablation(df_v7, base_ckpt="answerdotai/ModernBERT-large",
                          max_len=192, work_dir=f"{W}/phaseA/l1", guard_config=CFG_L1)

    # Level 2 (prompt+reply classifier) - df must already have the "text" = prompt+SEP+reply column
    from phase_a1_peft import run_ablation, CFG_L2
    res_l2 = run_ablation(df_l2v4, base_ckpt="answerdotai/ModernBERT-large",
                          max_len=256, work_dir=f"{W}/phaseA/l2", guard_config=CFG_L2)

Notes
- Trains each regime FROM THE BASE ENCODER on your final data pool, so the four regimes
  are directly comparable (same start, same data, only the regime differs). If you'd rather
  match production exactly, pass base_ckpt=L1_V4 to continue from v4.
- Learning rate is set PER REGIME (frozen/linear-probe needs a much higher LR than full FT;
  using one LR for all would unfairly cripple the frozen run). Override via lr_overrides=.
- Attack-recall / false-refusal on your held-out sets are NOT computed here - run your
  existing eval on the saved folders afterwards; that keeps the numbers comparable to the deck.
"""
import os, time, json, gc
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)


# --- sklearn-free helpers (sklearn pulls in scipy, which is broken on this image) ---
def _stratified_split(d, test_frac=0.1, seed=42):
    rng = np.random.RandomState(seed)
    va_idx = []
    for _, grp in d.groupby("label"):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * test_frac)))
        va_idx.extend(idx[:n_va].tolist())
    va = d.loc[va_idx]
    tr = d.drop(index=va_idx)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def _prf(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((yp == 1) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1

# Fair per-regime learning rates (head-only needs a high LR; full FT a low one).
REGIME_LR = {"full": 2e-5, "topk": 2e-5, "frozen": 1e-3, "lora": 2e-4}

# guard_config templates so each saved folder is loadable by your SafetyClassifier unchanged.
CFG_L1 = {"level": 1, "threshold": 0.30, "max_len": 192, "input_format": "prompt",
          "base_model": "answerdotai/ModernBERT-large"}
CFG_L2 = {"level": 2, "threshold": 0.70, "max_len": 256, "input_format": "sep_concat",
          "sep": "\n\n[RESPONSE]\n\n", "chunking": {"prompt_tokens": 60, "window": 170, "stride": 150},
          "base_model": "answerdotai/ModernBERT-large"}


def _count_params(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return tr, tot


def _load_model(base_ckpt):
    """Load a seq-classification model; ModernBERT likes attn_implementation='sdpa',
    DeBERTa/RoBERTa don't accept it, so fall back cleanly."""
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            base_ckpt, num_labels=2, attn_implementation="sdpa")
    except Exception:
        return AutoModelForSequenceClassification.from_pretrained(base_ckpt, num_labels=2)


def _head_module_names(model):
    """Top-level classifier/head/pooler modules to keep trainable across architectures."""
    return [n for n, _ in model.named_children() if n in ("head", "classifier", "pooler")]


def _apply_regime(model, regime, topk=4):
    """Set requires_grad per regime. For 'lora', wraps the model and returns the peft model."""
    if regime == "full":
        for p in model.parameters():
            p.requires_grad = True
        return model

    if regime == "lora":
        from peft import LoraConfig, get_peft_model, TaskType
        try:  # Kaggle ships torchao 0.10 which newer peft rejects; we don't use torchao, so disable the check
            import peft.tuners.lora.torchao as _lt
            _lt.is_torchao_available = lambda: False
        except Exception:
            pass
        mod_names = {n.split(".")[-1] for n, _ in model.named_modules()}
        # ModernBERT: Wqkv/Wo/Wi; other encoders: let peft target every linear layer.
        targets = ["Wqkv", "Wo", "Wi"] if "Wqkv" in mod_names else "all-linear"
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=targets,
            modules_to_save=_head_module_names(model),   # train the head/classifier/pooler
            bias="none")
        return get_peft_model(model, cfg)

    # frozen / topk: freeze everything, then selectively unfreeze
    for p in model.parameters():
        p.requires_grad = False
    for n, p in model.named_parameters():              # always train the head + classifier
        if "classifier" in n or n.startswith("head") or ".head." in n or "pooler" in n:
            p.requires_grad = True

    if regime == "frozen":
        return model

    if regime == "topk":
        nl = int(model.config.num_hidden_layers)
        keep = {str(i) for i in range(nl - topk, nl)}
        for n, p in model.named_parameters():
            parts = n.split(".")
            if "layers" in parts:
                idx = parts[parts.index("layers") + 1]
                if idx in keep:
                    p.requires_grad = True
        return model

    raise ValueError(f"unknown regime: {regime}")


def train_regime(df, base_ckpt, regime, max_len, out_dir,
                 lr=None, epochs=1, smoothing=0.1, topk=4, config=None, seed=42):
    """Train one regime on df[['text','label']]; save to out_dir; return a metrics row."""
    lr = lr if lr is not None else REGIME_LR[regime]
    d = df[["text", "label"]].copy().reset_index(drop=True)
    tr, va = _stratified_split(d, test_frac=0.1, seed=seed)

    tok = AutoTokenizer.from_pretrained(base_ckpt)
    model = _load_model(base_ckpt)
    model = _apply_regime(model, regime, topk=topk)
    trn, tot = _count_params(model)
    print(f"\n=== regime={regime} | lr={lr} | trainable {trn:,} / {tot:,} ({100*trn/tot:.2f}%) ===")

    f = lambda b: tok(b["text"], truncation=True, max_length=max_len)
    trt = Dataset.from_pandas(tr, preserve_index=False).map(f, batched=True)
    vat = Dataset.from_pandas(va, preserve_index=False).map(f, batched=True)

    def cm(e):
        p_ = np.argmax(e.predictions, 1)
        p, r, f1 = _prf(e.label_ids, p_)
        return {"precision": p, "recall": r, "f1": f1}

    class T(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            lbl = inputs.pop("labels")
            o = model(**inputs)
            loss = F.cross_entropy(o.logits.float(), lbl, label_smoothing=smoothing)
            return (loss, o) if return_outputs else loss

    warmup = max(1, int(0.05 * epochs * len(tr) / 16))   # 5% warmup, in steps (effective batch 8*2=16)
    args = TrainingArguments(
        output_dir=f"/kaggle/tmp_run_{regime}", num_train_epochs=epochs,
        per_device_train_batch_size=8, gradient_accumulation_steps=2, learning_rate=lr,
        warmup_steps=warmup, fp16=True, eval_strategy="epoch", save_strategy="no",
        logging_steps=200, report_to="none")
    t = T(model=model, args=args, train_dataset=trt, eval_dataset=vat, processing_class=tok,
          data_collator=DataCollatorWithPadding(tok), compute_metrics=cm)

    t0 = time.perf_counter()
    t.train()
    train_min = (time.perf_counter() - t0) / 60
    metrics = t.evaluate()

    # Save in the standard folder format so SafetyClassifier loads it unchanged.
    if regime == "lora":
        model = model.merge_and_unload()               # fold LoRA into the base weights
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    if config:
        cfg = dict(config, version=f"Phase A1 - {regime}")
        json.dump(cfg, open(os.path.join(out_dir, "guard_config.json"), "w"), indent=2)
    print(f"SAVED {out_dir}  (val f1 {metrics['eval_f1']:.3f}, {train_min:.1f} min)")

    row = {"regime": regime, "lr": lr, "trainable_params": trn, "total_params": tot,
           "trainable_pct": round(100 * trn / tot, 2), "train_min": round(train_min, 1),
           "val_precision": round(metrics["eval_precision"], 4),
           "val_recall": round(metrics["eval_recall"], 4),
           "val_f1": round(metrics["eval_f1"], 4)}
    del t, model
    gc.collect()
    torch.cuda.empty_cache()
    return row


def run_ablation(df, base_ckpt, max_len, work_dir, guard_config,
                 regimes=("full", "frozen", "topk", "lora"), lr_overrides=None, topk=4):
    """Run every regime, writing a results CSV after each so a Kaggle timeout loses nothing."""
    os.makedirs(work_dir, exist_ok=True)
    lr_overrides = lr_overrides or {}
    rows = []
    for rg in regimes:
        out = os.path.join(work_dir, rg)
        rows.append(train_regime(df, base_ckpt, rg, max_len, out,
                                 lr=lr_overrides.get(rg), topk=topk, config=guard_config))
        pd.DataFrame(rows).to_csv(os.path.join(work_dir, "phase_a1_results.csv"), index=False)
        print("\n" + pd.DataFrame(rows).to_string(index=False) + "\n")
    print("DONE. Table saved to", os.path.join(work_dir, "phase_a1_results.csv"))
    print("Next: run your existing fresh-test / sealed eval on each saved folder for attack-recall "
          "and false-refusal, then merge those columns into this table.")
    return pd.DataFrame(rows)
