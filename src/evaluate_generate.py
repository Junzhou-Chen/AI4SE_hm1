# src/evaluate_generate.py
# Run inference on JSONL/CSV and export a leaderboard-style CSV.
# Works with your finetuned CodeT5+ checkpoint.

import os, argparse, json, math
from typing import List, Dict, Tuple
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
import pandas as pd
from difflib import SequenceMatcher

# -----------------------
# Small dataset wrappers
# -----------------------
class JsonlDataset(Dataset):
    """Read a JSONL file and expose two columns: input_col and label_col."""
    def __init__(self, path: str, input_col: str, label_col: str):
        self.rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                self.rows.append({
                    "input": obj[input_col],
                    "label": obj[label_col],
                })

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class CsvDataset(Dataset):
    """Read a CSV file and expose two columns: input_col and label_col."""
    def __init__(self, path: str, input_col: str, label_col: str):
        df = pd.read_csv(path)
        if input_col not in df.columns:
            raise ValueError(f"Column '{input_col}' not found in CSV. Found: {list(df.columns)}")
        if label_col not in df.columns:
            raise ValueError(f"Column '{label_col}' not found in CSV. Found: {list(df.columns)}")
        self.inputs = df[input_col].astype(str).tolist()
        self.labels = df[label_col].astype(str).tolist()

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        return {"input": self.inputs[i], "label": self.labels[i]}


def str_score_0_100(pred: str, gold: str) -> float:
    """Return a 0-100 similarity score (not probability). Exact match -> 100."""
    if pred.strip() == gold.strip():
        return 100.0
    # Fallback to a similarity ratio to satisfy the "0-100" requirement
    return 100.0 * SequenceMatcher(None, pred.strip(), gold.strip()).ratio()


def chunked(iterable, n):
    """Yield successive n-sized chunks from iterable indices."""
    for i in range(0, len(iterable), n):
        yield range(i, min(i + n, len(iterable)))


def main():
    p = argparse.ArgumentParser()
    # I/O
    p.add_argument("--model_dir", default="runs/finetune_codet5p", help="Finetuned checkpoint to load")
    p.add_argument("--tokenizer_dir", default=None, help="If None, use <model_dir>/tokenizer")
    p.add_argument("--input_path", required=True, help="Path to JSONL or CSV")
    p.add_argument("--input_format", choices=["jsonl", "csv"], required=True)
    p.add_argument("--input_col", required=True, help="Column name for the model input")
    p.add_argument("--label_col", required=True, help="Column name for the expected output")
    p.add_argument("--out_csv", required=True, help="Where to write the result CSV")
    # Gen settings
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--no_fp16", action="store_true", help="Disable fp16 autocast during generation")
    args = p.parse_args()

    # Tokenizer & model
    tok_dir = args.tokenizer_dir or os.path.join(args.model_dir, "tokenizer")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir)
    model.resize_token_embeddings(len(tokenizer))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Dataset
    if args.input_format == "jsonl":
        ds = JsonlDataset(args.input_path, args.input_col, args.label_col)
    else:
        ds = CsvDataset(args.input_path, args.input_col, args.label_col)

    # Batched generation
    results = []
    use_autocast = (not args.no_fp16) and torch.cuda.is_available()
    for idx_range in chunked(range(len(ds)), args.batch_size):
        batch = [ds[i] for i in idx_range]
        inputs = [ex["input"] for ex in batch]
        labels = [ex["label"] for ex in batch]

        enc = tokenizer(
            inputs,
            max_length=1024,  # safeguard for long functions
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            if use_autocast:
                # Mixed precision only helps memory/throughput; generation is deterministic w.r.t. logits.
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

        # Ensure we pass ints to the fast tokenizer to avoid overflow errors
        pred_texts = tokenizer.batch_decode(gen_ids.tolist(), skip_special_tokens=True)

        for inp, gold, pred in zip(inputs, labels, pred_texts):
            score = str_score_0_100(pred, gold)
            correct = (pred.strip() == gold.strip())
            results.append({
                "Input": inp,
                "Correct": str(bool(correct)).lower(),  # true/false as text
                "Expected if": gold,
                "Predicted if": pred,
                "Prediction score (0-100)": round(score, 2),
            })

    # Write CSV in the exact required shape
    out_df = pd.DataFrame(results, columns=[
        "Input", "Correct", "Expected if", "Predicted if", "Prediction score (0-100)"
    ])
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Wrote {len(out_df)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()

'''
CUDA_VISIBLE_DEVICES=0 \
python -u src/evaluate_generate.py \
  --model_dir runs/finetune_codet5p \
  --input_path data/processed/finetune_test.jsonl \
  --input_format jsonl \
  --input_col masked_function \
  --label_col condition \
  --out_csv generated-testset.csv \
  --batch_size 16 --max_new_tokens 64 --num_beams 1
'''