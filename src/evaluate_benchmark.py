# src/evaluate_benchmark.py
# Evaluate on benchmark_if_only.csv which has raw code (no masked_function/condition).
# It extracts the first `if <cond>:` from code, masks it with <extra_id_0>,
# feeds the model, and exports a leaderboard-style CSV.

import os, re, ast, argparse, json
from typing import Optional, Tuple, List
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from difflib import SequenceMatcher

COND_TOKEN = "<extra_id_0>"

def extract_first_if_condition(src: str) -> Optional[Tuple[str, Tuple[int, int]]]:
    """Return (condition_text, (start, end)) of the FIRST top-most `if <cond>:` in the code.
    It prefers AST-based extraction; falls back to a regex if AST source segments are unavailable.
    The (start, end) are character offsets in `src` for the condition only (without 'if'/'colon').
    """
    # Try AST first (keeps indentation, ignores 'elif' as separate If in AST as well).
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                # Get exact text of the test expression
                cond_text = ast.get_source_segment(src, node.test)
                if cond_text:
                    # Now find precise char span of cond_text following 'if' and before ':'
                    # We anchor on the line where node.lineno starts.
                    # ast.get_source_segment gives text but not positions; compute span by search.
                    # We search for "if <cond_text> :" pattern from the line start.
                    line_start = src.splitlines(keepends=True)[:node.lineno-1]
                    offset0 = sum(len(l) for l in line_start)
                    # Build a conservative pattern: 'if' + any spaces + cond_text + optional spaces + ':'
                    pat = re.compile(r'\bif\s*' + re.escape(cond_text) + r'\s*:', re.DOTALL)
                    m = pat.search(src, pos=offset0)
                    if m:
                        # span of the condition only is the middle part inside the match
                        before = re.compile(r'\bif\s*').search(m.group(0)).end()
                        # Compute absolute positions
                        abs_start = m.start() + before
                        abs_end = m.end() - 1  # exclude ':' at the end
                        return cond_text, (abs_start, abs_end)
        # Fallthrough to regex if no If found
    except Exception:
        pass

    # Regex fallback: first line that looks like "if <something>:"
    # Avoid matching "elif" and inline "if" in comprehension by anchoring to line start (allow indent).
    regex = re.compile(r'^[ \t]*if\s+(.+?)\s*:\s*(#.*)?$', re.MULTILINE)
    m = regex.search(src)
    if not m:
        return None
    cond_text = m.group(1)
    # Compute absolute char span for the condition only
    abs_start = m.start(1)
    abs_end = m.end(1)
    return cond_text, (abs_start, abs_end)

def mask_condition(src: str, span: Tuple[int, int]) -> str:
    """Replace the condition at `span` with the special token, keeping the ':' intact."""
    s, e = span
    return src[:s] + COND_TOKEN + src[e:]

def str_score_0_100(pred: str, gold: str) -> float:
    """Return a 0-100 similarity score (not probability). Exact match -> 100."""
    if pred.strip() == gold.strip():
        return 100.0
    return 100.0 * SequenceMatcher(None, pred.strip(), gold.strip()).ratio()

def chunk_indices(n: int, bs: int):
    """Yield index ranges for batching."""
    for i in range(0, n, bs):
        yield range(i, min(i + bs, n))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True, help="Path to benchmark_if_only.csv")
    ap.add_argument("--model_dir", default="runs/finetune_codet5p", help="Finetuned checkpoint dir")
    ap.add_argument("--tokenizer_dir", default=None, help="If None, use <model_dir>/tokenizer")
    ap.add_argument("--out_csv", default="provided-testset.csv")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--no_fp16", action="store_true", help="Disable fp16 autocast during generation")
    args = ap.parse_args()

    # Load CSV; must contain 'code'
    df = pd.read_csv(args.csv_path)
    if "code" not in df.columns:
        raise ValueError(f"CSV must contain a 'code' column. Found: {list(df.columns)}")

    # Build inputs (masked_function) and labels (condition) on the fly
    inputs, labels, keep_idx = [], [], []
    for i, code in enumerate(df["code"].astype(str).tolist()):
        ext = extract_first_if_condition(code)
        if not ext:
            # skip rows that have no if-condition
            continue
        cond, span = ext
        masked = mask_condition(code, span)
        inputs.append(masked)
        labels.append(cond)
        keep_idx.append(i)

    if len(inputs) == 0:
        raise RuntimeError("No usable rows with an `if <cond>:` found in the CSV.")

    # Load tokenizer & model
    tok_dir = args.tokenizer_dir or os.path.join(args.model_dir, "tokenizer")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir)
    model.resize_token_embeddings(len(tokenizer))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    results = []
    use_autocast = (not args.no_fp16) and torch.cuda.is_available()

    for idx_range in chunk_indices(len(inputs), args.batch_size):
        batch_inputs = [inputs[i] for i in idx_range]
        batch_labels = [labels[i] for i in idx_range]

        enc = tokenizer(
            batch_inputs,
            max_length=1024,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            if use_autocast:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    gen_ids = model.generate(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                        num_beams=args.num_beams,
                        max_new_tokens=args.max_new_tokens,
                    )
            else:
                gen_ids = model.generate(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                )

        # Convert to Python ints before decoding (avoids fast tokenizer overflow issue)
        pred_texts = tokenizer.batch_decode(gen_ids.tolist(), skip_special_tokens=True)

        for inp, gold, pred in zip(batch_inputs, batch_labels, pred_texts):
            score = str_score_0_100(pred, gold)
            correct = (pred.strip() == gold.strip())
            results.append({
                "Input": inp,
                "Correct": str(bool(correct)).lower(),
                "Expected if": gold,
                "Predicted if": pred,
                "Prediction score (0-100)": round(score, 2),
            })

    out_df = pd.DataFrame(results, columns=[
        "Input", "Correct", "Expected if", "Predicted if", "Prediction score (0-100)"
    ])
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Wrote {len(out_df)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()


'''
CUDA_VISIBLE_DEVICES=0 \
python -u src/evaluate_benchmark.py \
  --model_dir runs/finetune_codet5p \
  --csv_path data/processed/benchmark_if_only.csv \
  --out_csv provided-testset.csv \
  --batch_size 16 --max_new_tokens 64 --num_beams 1
'''