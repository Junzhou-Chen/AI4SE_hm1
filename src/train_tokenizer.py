# src/train_tokenizer.py
# Train a brand-new tokenizer from repos/ code (no pretrained tokenizer used).

import argparse, os, json
from pathlib import Path
from typing import Iterable

# Hugging Face "tokenizers" (Rust backend)
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.trainers import UnigramTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.normalizers import NFKC
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>", "<extra_id_0>"]

def iter_code(repo_dir: str) -> Iterable[str]:
    """Yield code lines from repos/*.py for training the tokenizer."""
    for p in Path(repo_dir).rglob("*.py"):
        # skip obvious junk dirs
        parts = [s.lower() for s in p.parts]
        if any(x in parts for x in ("tests", "test", "__pycache__", "build", "dist", "site-packages", "migrations")):
            continue
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        # yield per-line to reduce memory
        for line in txt.splitlines():
            yield line

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", default="repos")
    ap.add_argument("--out-dir", default="tokenizer")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--min-frequency", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Build a brand-new Unigram tokenizer
    tokenizer = Tokenizer(Unigram())
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = ByteLevel()  # robust on code; keeps bytes safe

    trainer = UnigramTrainer(
        vocab_size=args.vocab_size,
        unk_token="<unk>",
        special_tokens=SPECIAL_TOKENS,
        min_frequency=args.min_frequency,
        show_progress=True,
    )

    # Train from iterator (no pretrained tokenizer involved)
    tokenizer.train_from_iterator(iter_code(args.repos_dir), trainer=trainer)

    # Post-processing (T5-like special tokens; simple template)
    tokenizer.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 1), ("</s>", 2)]
    )

    # Wrap as PreTrainedTokenizerFast so Transformers can use it
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=["<extra_id_0>"]
    )

    # Save to disk (tokenizer.json + tokenizer_config.json)
    tok_json = os.path.join(args.out_dir, "tokenizer.json")
    fast.save_pretrained(args.out_dir)  # writes tokenizer.json & tokenizer_config.json
    print(f"Saved tokenizer to {args.out_dir} (vocab size={len(fast)})")

if __name__ == "__main__":
    main()

'''
python -u src/train_tokenizer.py --repos-dir repos --out-dir tokenizer --vocab-size 32000
'''