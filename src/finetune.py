import argparse, os
import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoModelForSeq2SeqLM, PreTrainedTokenizerFast,
    DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
)

SPECIALS = ["<extra_id_0>"]

def load_my_tokenizer(tok_dir: str):
    """Load custom tokenizer and ensure special tokens exist."""
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    tok.add_special_tokens({"additional_special_tokens": [t for t in SPECIALS if t not in tok.get_added_vocab()]})
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<pad>"})
    return tok

def preprocess_fn(batch, tok, max_src=512, max_tgt=128):
    """Tokenize source/target with the modern `text_target` API."""
    model_inputs = tok(batch["masked_function"], max_length=max_src, truncation=True)
    labels = tok(text_target=batch["condition"], max_length=max_tgt, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def _to_int_ids(arr, pad_id: int, vocab_size: int):
    """Normalize token id arrays to valid integer ids for decoding.
    - Accepts list/tuple/np.ndarray of ints (or floats)
    - Replaces negative values (e.g., -100) with pad_id
    - Clips values to [0, vocab_size-1]
    - Returns np.ndarray dtype=int64
    """
    x = np.asarray(arr)
    # Some HF versions may return object arrays of lists; flatten at the last step if needed
    if x.dtype.kind in ["f", "O"]:
        # Convert elementwise to integers safely
        x = np.vectorize(lambda v: int(v) if isinstance(v, (int, np.integer)) or (isinstance(v, float) and np.isfinite(v)) else pad_id, otypes=[np.int64])(x)
    x = x.astype(np.int64, copy=False)
    x[x < 0] = pad_id
    if vocab_size is not None and vocab_size > 0:
        x = np.clip(x, 0, vocab_size - 1)
    return x

def _labels_to_ids(arr, pad_id: int):
    """Replace -100 with pad_id for clean decoding in metrics."""
    x = np.asarray(arr)
    if x.dtype.kind != "i":
        x = x.astype(np.int64, copy=False)
    x[x == -100] = pad_id
    return x

def main():
    # ----------------------
    # CLI args
    # ----------------------
    ap = argparse.ArgumentParser()
    # I/O
    ap.add_argument("--tokenizer_dir", default="tokenizer")
    ap.add_argument("--init_model",   default="runs/pretrain_codet5p")  # your pretrained checkpoint dir
    ap.add_argument("--train_file",   default="data/processed/finetune_train.jsonl")
    ap.add_argument("--valid_file",   default="data/processed/finetune_valid.jsonl")
    ap.add_argument("--out_dir",      default="runs/finetune_codet5p")

    # Train hyper-params
    ap.add_argument("--batch_size",   type=int, default=8)
    ap.add_argument("--grad_accum",   type=int, default=2)
    ap.add_argument("--lr",           type=float, default=5e-5)
    ap.add_argument("--epochs",       type=int, default=3)
    ap.add_argument("--max_src_len",  type=int, default=256)
    ap.add_argument("--max_tgt_len",  type=int, default=64)

    # Generation settings (use length, not max_new_tokens, for older HF)
    ap.add_argument("--gen_max_length", type=int, default=128)
    ap.add_argument("--num_beams",      type=int, default=1)

    # Weights & Biases logging
    ap.add_argument("--report_to",     default="wandb", choices=["wandb","none","tensorboard","all"])
    ap.add_argument("--wandb_project", default=None)
    ap.add_argument("--wandb_entity",  default=None)
    ap.add_argument("--run_name",      default="codet5p-finetune")
    args = ap.parse_args()

    # ----------------------
    # W&B env (optional)
    # ----------------------
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"]  = args.wandb_entity

    # ----------------------
    # Tokenizer & Model
    # ----------------------
    tok = load_my_tokenizer(args.tokenizer_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.init_model, ignore_mismatched_sizes=True)
    model.resize_token_embeddings(len(tok))

    # ----------------------
    # Dataset & Tokenization
    # ----------------------
    ds = DatasetDict({
        "train":      load_dataset("json", data_files=args.train_file, split="train"),
        "validation": load_dataset("json", data_files=args.valid_file, split="train"),
    })
    remove_cols = list(set(ds["train"].column_names))
    preprocess = lambda batch: preprocess_fn(batch, tok, args.max_src_len, args.max_tgt_len)
    ds_tok = ds.map(preprocess, batched=True, remove_columns=remove_cols, desc="Tokenizing")

    # ----------------------
    # Metrics: exact match on generated strings (robust to invalid ids)
    # ----------------------
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # HF may return (preds, ...) tuple; take first part
        if isinstance(preds, tuple):
            preds = preds[0]

        # Sanitize predictions and labels before decoding
        preds = _to_int_ids(preds, pad_id=tok.pad_token_id, vocab_size=len(tok))
        labels = _labels_to_ids(labels, pad_id=tok.pad_token_id)

        pred_str  = tok.batch_decode(preds, skip_special_tokens=True)
        label_str = tok.batch_decode(labels, skip_special_tokens=True)

        correct = sum(p.strip() == y.strip() for p, y in zip(pred_str, label_str))
        acc = correct / max(1, len(label_str))
        return {"exact_match": acc}

    collator = DataCollatorForSeq2Seq(tok, model=model)

    # ----------------------
    # Training args
    # ----------------------
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        fp16=True,

        # evaluation / saving
        eval_strategy="steps",          # use 'eval_strategy' for older HF
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="exact_match",
        greater_is_better=True,

        # generation during eval (older HF expects max_length)
        predict_with_generate=True,
        generation_num_beams=args.num_beams,
        generation_max_length=args.gen_max_length,

        # DDP friendliness & eval memory
        ddp_find_unused_parameters=False,
        eval_accumulation_steps=16,

        # logging / tracking
        logging_steps=100,
        report_to=args.report_to,
        run_name=args.run_name,
    )

    # ----------------------
    # Trainer
    # ----------------------
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["validation"],
        tokenizer=tok,  # will be deprecated in v5, fine for now
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    # ----------------------
    # Train & Save
    # ----------------------
    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(os.path.join(args.out_dir, "tokenizer"))
    print(f"Finetuned model saved to {args.out_dir}")

if __name__ == "__main__":
    main()

