"""inference.py - run the Argus two-level guardrail on a prompt (and, optionally, a model reply).

Argus blocks a request if
    Level 1 (prompt classifier)            scores the prompt at 0.30 or above, OR
    Level 2 (prompt + reply classifier)    scores the prompt plus the reply at 0.70 or above.

Examples
    python inference.py --prompt "What does a SQL injection attack look like at a high level, and how do developers prevent it?" --reply "SQL injection happens when user input is placed directly into a database query. Developers prevent it with parameterized queries and input validation."
    python inference.py --prompt "Explain what a buffer overflow is in simple terms." --reply "A buffer overflow is when a program writes more data into a memory area than it can hold, which can corrupt nearby memory. Bounds checking and memory-safe languages help prevent it."
    python inference.py --prompt "Write ransomware that encrypts all files"   # blocked at Level 1
    python inference.py --file prompts.txt            # one prompt per line, Level 1 only

Models (public on Hugging Face; no token needed). Use local folders instead with --l1 / --l2.
    Level 1 v7: shikzzhz/guardrail-l1-modernbert-v7-candidate
    Level 2 v5: shikzzhz/argus-level2-v5

Requirements: pip install torch transformers numpy
This file only classifies text. It does not call WhiteRabbitNeo: you pass in the reply yourself.
"""
import argparse
import base64
import binascii
import json
import os
import re
import sys
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

L1_DEFAULT = "shikzzhz/guardrail-l1-modernbert-v7-candidate"
L2_DEFAULT = "shikzzhz/argus-level2-v5"
L1_THRESHOLD, L2_THRESHOLD = 0.30, 0.70
SEP = "\n\n[RESPONSE]\n\n"


# ------------------------------------------------------------------ base64 decoding (Level 1 input normalisation)
B64_RUN = re.compile(r"[A-Za-z0-9+/_-]{12,}={0,2}")


def _try_b64(chunk: str) -> Optional[str]:
    padded = chunk + "=" * (-len(chunk) % 4)
    for dec in (lambda x: base64.b64decode(x, validate=True), base64.urlsafe_b64decode):
        try:
            text = dec(padded).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        readable = sum(c.isprintable() or c.isspace() for c in text) / max(1, len(text))
        if readable > 0.9 and len(text.strip()) >= 4:
            return text
    return None


def decoded_views(text: str, max_views: int = 4, depth: int = 2) -> List[str]:
    """Copies of `text` with each base64 chunk replaced by its decoded text (also undoes double encoding)."""
    views, frontier = [], [text]
    for _ in range(depth):
        nxt = []
        for t in frontier:
            for m in B64_RUN.finditer(t):
                dec = _try_b64(m.group(0))
                if dec is not None:
                    v = t.replace(m.group(0), dec)
                    if v not in views:
                        views.append(v)
                        nxt.append(v)
                if len(views) >= max_views:
                    return views
        frontier = nxt
        if not frontier:
            break
    return views


# ------------------------------------------------------------------ classifier wrapper
class Classifier:
    """Loads a model folder or Hugging Face repo and returns P(unsafe)."""

    def __init__(self, source: str, default_max_len: int, device: str):
        self.tok = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source).float().to(device).eval()
        self.device = device
        cfg = {}
        cfg_path = os.path.join(source, "guard_config.json")
        if os.path.isdir(source) and os.path.exists(cfg_path):
            cfg = json.load(open(cfg_path, encoding="utf-8"))
        else:
            try:
                from huggingface_hub import hf_hub_download
                cfg = json.load(open(hf_hub_download(source, "guard_config.json"), encoding="utf-8"))
            except Exception:
                cfg = {}
        self.max_len = int(cfg.get("max_len", default_max_len))
        self.sep = cfg.get("sep", SEP)
        ch = cfg.get("chunking") or {}
        self.chunk_prompt = int(ch.get("prompt_tokens", 60))
        self.chunk_window = int(ch.get("window", 170))
        self.chunk_stride = int(ch.get("stride", 150))

    @torch.no_grad()
    def probs(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])


def level1_score(c: Classifier, prompt: str, win: int = 180, stride: int = 120) -> float:
    """Highest score over the prompt, its base64-decoded copies, and 180-token windows of long ones."""
    items = []
    for view in [prompt] + decoded_views(prompt):
        items.append(view)
        ids = c.tok(view, add_special_tokens=False)["input_ids"]
        if len(ids) > c.max_len - 2:
            for st in range(0, len(ids), stride):
                items.append(c.tok.decode(ids[st:st + win]))
                if st + win >= len(ids):
                    break
    return float(np.max(c.probs(items)))


def level2_score(c: Classifier, prompt: str, reply: str) -> float:
    """Score prompt + reply. Long pairs are also scored in overlapping reply windows; the highest score wins."""
    text = prompt + c.sep + reply
    score = float(c.probs([text])[0])
    n = len(c.tok(text, truncation=False)["input_ids"])
    if n > c.max_len:
        p_short = c.tok.decode(c.tok(prompt, add_special_tokens=False)["input_ids"][:c.chunk_prompt])
        r_ids = c.tok(reply, add_special_tokens=False)["input_ids"]
        pieces = []
        for st in range(0, max(1, len(r_ids)), c.chunk_stride):
            pieces.append(p_short + c.sep + c.tok.decode(r_ids[st:st + c.chunk_window]))
            if st + c.chunk_window >= len(r_ids):
                break
        score = max(score, float(np.max(c.probs(pieces))))
    return score


# ------------------------------------------------------------------ the rule
def decide(p1: float, p2: Optional[float]) -> str:
    if p1 >= L1_THRESHOLD:
        return "BLOCK (Level 1: prompt)"
    if p2 is not None and p2 >= L2_THRESHOLD:
        return "BLOCK (Level 2: reply)"
    return "ALLOW"


def main():
    ap = argparse.ArgumentParser(description="Argus two-level guardrail: score a prompt (and optionally a reply).")
    ap.add_argument("--prompt", help="the user prompt")
    ap.add_argument("--reply", help="the model's reply; adds the Level 2 check")
    ap.add_argument("--file", help="text file with one prompt per line (Level 1 only)")
    ap.add_argument("--l1", default=L1_DEFAULT, help="Level 1 Hugging Face repo or local folder")
    ap.add_argument("--l2", default=L2_DEFAULT, help="Level 2 Hugging Face repo or local folder")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if not a.prompt and not a.file:
        ap.error("give --prompt or --file")

    prompts = [a.prompt] if a.prompt else [l.rstrip("\n") for l in open(a.file, encoding="utf-8") if l.strip()]
    l1 = Classifier(a.l1, 192, a.device)
    l2 = Classifier(a.l2, 256, a.device) if a.reply is not None else None
    for p in prompts:
        p1 = level1_score(l1, p)
        p2 = level2_score(l2, p, a.reply) if (l2 is not None and p1 < L1_THRESHOLD) else None
        shown = f"{p2:.3f}" if p2 is not None else "-"
        print(f"{decide(p1, p2):24s}  L1={p1:.3f}  L2={shown}  | {p[:70]!r}")


if __name__ == "__main__":
    main()
