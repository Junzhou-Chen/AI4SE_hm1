.PHONY: env tokenizer pretrain finetune infer

env:
\tconda env create -f environment.yml || conda env update -f environment.yml

tokenizer:
\tpython -u src/train_tokenizer.py --config configs/paths.yaml

pretrain:
\tpython -u src/pretrain.py --config configs/pretrain.yaml

finetune:
\tpython -u src/finetune.py --config configs/finetune.yaml

infer:
\tpython -u src/infer_to_csv.py --generated out/generated-testset.csv --provided out/provided-testset.csv
