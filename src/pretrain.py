# src/pretrain.py
# Pretrain CodeT5+ (encoder-decoder) with your own tokenizer on span-denoising data.
# Now with Weights & Biases logging.

import argparse, os
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM, PreTrainedTokenizerFast,
    DataCollatorForSeq2Seq, Trainer, TrainingArguments
)

SPECIALS = ["<extra_id_0>"]

def load_my_tokenizer(tok_dir):
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    # Ensure special tokens exist
    tok.add_special_tokens({"additional_special_tokens": [t for t in SPECIALS if t not in tok.get_added_vocab()]})
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<pad>"})
    return tok

def preprocess_fn(batch, tok, max_src=512, max_tgt=128):
    # New API: use text_target=... instead of as_target_tokenizer (deprecated)
    model_inputs = tok(batch["input"], max_length=max_src, truncation=True)
    labels = tok(text_target=batch["target"], max_length=max_tgt, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer_dir", default="tokenizer")
    ap.add_argument("--model_name", default="Salesforce/codet5p-220m")  # CodeT5+
    ap.add_argument("--data_file", default="data/processed/pretrain.jsonl")
    ap.add_argument("--out_dir", default="runs/pretrain_codet5p")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_src_len", type=int, default=512)
    ap.add_argument("--max_tgt_len", type=int, default=128)

    # ----- W&B args -----
    ap.add_argument("--report_to", default="wandb", choices=["wandb","none","tensorboard","all"],
                    help="Where to report training logs. Set to 'wandb' to enable W&B.")
    ap.add_argument("--wandb_project", default=None, help="Override WANDB_PROJECT env if set")
    ap.add_argument("--wandb_entity", default=None, help="Team/account name (optional)")
    ap.add_argument("--run_name", default="codet5p-pretrain", help="Run name shown in W&B")
    args = ap.parse_args()

    # Respect explicit W&B settings via env if provided
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity

    tok = load_my_tokenizer(args.tokenizer_dir)

    # Load CodeT5+ weights but with our tokenizer; resize embeddings to our vocab
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name,
        ignore_mismatched_sizes=True  # allow different vocab size
    )
    model.resize_token_embeddings(len(tok))  # align embedding matrix to new tokenizer size

    # load data
    ds = load_dataset("json", data_files=args.data_file, split="train")

    # tokenize
    preprocess = lambda batch: preprocess_fn(batch, tok, args.max_src_len, args.max_tgt_len)
    ds_tok = ds.map(preprocess, batched=True, remove_columns=ds.column_names, desc="Tokenizing")

    collator = DataCollatorForSeq2Seq(tok, model=model)

    training_args = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        fp16=True,
        ddp_find_unused_parameters=False,
        # ----- logging / reporting -----
        logging_steps=100,               # push metrics every N steps
        report_to=args.report_to,        # "wandb" enables W&B integration
        run_name=args.run_name,          # shows up in W&B UI
        # ----- checkpoints -----
        save_steps=2000,
        save_total_limit=2,
        # keep HF from trying to push to other trackers by default
        load_best_model_at_end=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        tokenizer=tok,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(os.path.join(args.out_dir, "tokenizer"))
    print(f"Pretrained model saved to {args.out_dir}")

if __name__ == "__main__":
    main()

'''
CUDA_VISIBLE_DEVICES=0,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc-per-node=3 src/pretrain.py \
  --tokenizer_dir tokenizer \
  --model_name Salesforce/codet5p-220m \
  --data_file data/processed/pretrain.jsonl \
  --out_dir runs/pretrain_codet5p \
  --epochs 2 --batch_size 3 --grad_accum 4 \
  --max_src_len 256 --max_tgt_len 64 \
  --report_to wandb --run_name "codet5p-pretrain-e3-ddp-3gpu"
'''