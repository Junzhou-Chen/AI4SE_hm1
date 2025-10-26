# If-Condition Mining with CodeT5+

**CSCI680-01-F25 – AI for Software Engineering · Assignment 1**

## 1 · Overview

This assignment builds a small end-to-end ML pipeline that **predicts the missing `if` condition** within a Python function.

You will:

1. **Collect** Python source code from open-source GitHub repositories.
2. **Create two datasets**
   - a span-denoising corpus for continued pre-training,
   - a task dataset mapping `(masked_function → original_if_condition)`.
3. **Train models**
   - optionally continue pre-training CodeT5+ on your corpus,
   - then fine-tune it for the if-condition prediction task.
4. **Evaluate** the fine-tuned model on both your custom test set and the provided benchmark, and export CSV reports.

Deliverables:

- short project report
- two CSV files: `generated-testset.csv` (your test set) and `provided-testset.csv` (the benchmark).

------

## 2 · Repository structure

```
data/
  raw/
    raw_repos.txt
  processed/
    pretrain.jsonl
    finetune_train.jsonl
    finetune_valid.jsonl
    finetune_test.jsonl
    benchmark_if_only.csv
repos/                      # cloned repositories
runs/
  pretrain_codet5p/
  finetune_codet5p/
src/
  crawl_github.py
  extract_if_samples.py
  build_pretrain_corpus.py
  train_tokenizer.py
  pretrain.py
  finetune.py
  evaluate_generate.py
  evaluate_benchmark.py
```

------

## 3 · Environment setup

### Create Conda environment

```bash
conda create -n torch-env python=3.11 -y
conda activate torch-env
```

### Install PyTorch 2.6 (CUDA 11.8)

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu118
```

### Install dependencies

```bash
pip install -r requirements.txt
```

------

## 4 · End-to-end workflow

> Run all commands from the project root directory.
>  Use `torchrun` for multi-GPU stages.

### 0) Prepare repository list

Create `data/raw/raw_repos.txt`, each line containing `owner/repo` or a full GitHub URL.
 (Optional) use GitHub CLI to auto-generate candidates:

```bash
gh auth login
gh search repos \
  --language Python \
  --stars ">50" \
  --archived=false \
  --include-forks=false \
  --license MIT,Apache-2.0,BSD-3-Clause \
  --limit 100 \
  --json fullName -q '.[].fullName' \
  > data/raw/raw_repos.txt

wc -l data/raw/raw_repos.txt
sed -n '1,10p' data/raw/raw_repos.txt
```

### 1) Clone or update repositories

```bash
export GITHUB_TOKEN=$(gh auth token)
python -u src/crawl_github.py \
  --root . \
  --min-stars 50 \
  --allowed-licenses MIT Apache-2.0 BSD-3-Clause \
  --exclude-archived \
  --exclude-forks \
  --concurrency 8
```

### 2) Extract if-condition samples (fine-tune dataset)

```bash
python -u src/extract_if_samples.py \
  --repos-dir repos \
  --out-dir data/processed \
  --max-files-per-repo 200 \
  --min-condition-tokens 1 \
  --verbose
```

Produces:

```
finetune_train.jsonl
finetune_valid.jsonl
finetune_test.jsonl
```

Each record: *function with masked if → original condition.*

### 3) Build pre-training corpus (span denoising)

```bash
python -u src/build_pretrain_corpus.py \
  --repos-dir repos \
  --out-file data/processed/pretrain.jsonl \
  --max-per-func 1 \
  --target-min-len 8 \
  --target-max-len 64 \
  --seed 42
```

Creates T5-style masked samples: input = function text with `<extra_id_0>`,
 target = the removed span.

### 4) Train domain tokenizer (SentencePiece)

```bash
python -u src/train_tokenizer.py \
  --repos-dir repos \
  --out-dir tokenizer \
  --vocab-size 32000
```

### 5) Continue pre-training CodeT5+

Example using GPUs 0-2:

```bash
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
```

### 6) Fine-tune on if-condition prediction

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc-per-node=3 src/finetune.py \
  --tokenizer_dir tokenizer \
  --init_model runs/pretrain_codet5p \
  --train_file data/processed/finetune_train.jsonl \
  --valid_file data/processed/finetune_valid.jsonl \
  --out_dir runs/finetune_codet5p \
  --epochs 3 --batch_size 4 --grad_accum 4 \
  --report_to wandb --run_name "codet5p-finetune-ddp3"
```

### 7) Evaluate on generated test set

Creates `generated-testset.csv`:

```bash
CUDA_VISIBLE_DEVICES=0 \
python -u src/evaluate_generate.py \
  --model_dir runs/finetune_codet5p \
  --input_path data/processed/finetune_test.jsonl \
  --input_format jsonl \
  --input_col masked_function \
  --label_col condition \
  --out_csv generated-testset.csv \
  --batch_size 16 --max_new_tokens 64 --num_beams 1
```

### 8) Evaluate on provided benchmark

`benchmark_if_only.csv` columns:

- `id`: sample ID
- `code`: full Python function (one `if` will be masked)
- `docstring`: optional function description

Evaluation produces `provided-testset.csv`:

```bash
CUDA_VISIBLE_DEVICES=0 \
python -u src/evaluate_benchmark.py \
  --model_dir runs/finetune_codet5p \
  --csv_path data/processed/benchmark_if_only.csv \
  --out_csv provided-testset.csv \
  --batch_size 16 --max_new_tokens 64 --num_beams 1
```

Each CSV must include:

```
Input, Correct, Expected if, Predicted if, Prediction score (0-100)
```

- **Correct** – `true` or `false` (exact string match).
- **Prediction score (0-100)** – similarity scaled to [0, 100]; exact match = 100.

------

