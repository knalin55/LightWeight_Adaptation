"""Continued pretraining of the full model, optionally with LoRA.

The second baseline: either every parameter is updated (plain CPT) or the
update is restricted to LoRA matrices of rank ``--r``, which are merged back
into the backbone before saving.
"""

from paths import DATA_DIR, HF_CACHE_DIR, RUNS_DIR, MODELS_DIR

# Older torch builds lack the dtype that recent transformers releases look
# up at import time; alias it so the import does not fail.
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    setattr(torch, "float8_e8m0fnu", torch.float32)


from collections import defaultdict
dataset = defaultdict(dict)
import argparse
import pandas as pd 
# from gensim.models import FastText
from utils_copy import create_embeddings, create_mbertEmbeddings, freeze_emb, compute_metrics, preprocess_logits_for_metrics
import transformers
import shutil
import re
from peft import LoraModel, LoraConfig
import numpy as np
from safetensors.torch import load_file
import os 
import torch
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils_gpt import get_greedy_schedule, GreedyLR
# embed-muse/muse-avg, model, train-full/partial/invert, lang, 
torch.set_float32_matmul_precision('high')
print(torch.__version__)
parser = argparse.ArgumentParser()

parser.add_argument("--embed_path", default=None, type=str, help="Path to the embedding file")
parser.add_argument("--embed", default=None, type=str, help="Which embedding to use: mbert/fasttext/muse/muse_swapped/isovec")
parser.add_argument("--exp_name", default="lw_adapt", type=str, help="Which embedding to use: mbert/fasttext/muse/muse_swapped/isovec")
parser.add_argument("--vocab", default=None, type=str, help="custom/mbert")
parser.add_argument("--train", default="full", type=str, help="full/partial/inverse")
parser.add_argument("--model", default="google-bert/bert-base-multilingual-cased", type=str, help="Which model to use as base model")
parser.add_argument("--mname", default="mmbert", type=str, help="Which model to use as base model")
parser.add_argument("--proj_model", default=None, type=str, help="Which model to use as base model")
parser.add_argument("--batch_size", default=24, type=int, help="Batch Size")
parser.add_argument("--epochs", default=50, type=int, help="No. of Epochs")
parser.add_argument("--seed", default=0, type=int, help="No. of Epochs")
#parser.add_argument("--train", default=None, type=str, help="Type of training - full/partial-emb/partial-nonemb") # partial emb: Training only embeddings. Weight tying is constant
parser.add_argument("--lang", default="ga,br,cy", type=str, help="Languages")
parser.add_argument("--output_dir", default=None, type=str, help="Languages")
parser.add_argument("--resumefromckpt", default=None, type=str, help="Random embeddings")
parser.add_argument("--debug", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--pretrained", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--dsize", default=500000, type=int, help="Size of the dataset")
parser.add_argument("--hp_tuning", default=False, action="store_true", help="Size of the dataset")
parser.add_argument("--r", default=128, type=int, help="LoRA rank")
parser.add_argument("--lora", default=False, action="store_true", help="Size of the dataset")

from transformers.activations import get_activation
from transformers import BertModel, BertConfig, ModernBertConfig
import torch.nn as nn
import torch


def main(args: argparse.Namespace) -> None:
    import transformers
    
    transformers.set_seed(args.seed)
    
    langs = [lng.strip() for lng in args.lang.split(",")]
    if args.model == "random":
        mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
    else:
        mtokenizer = transformers.AutoTokenizer.from_pretrained(args.model, cache_dir=HF_CACHE_DIR)

    import torch

    # ---- data -------------------------------------------------------------
    # One monolingual file per language and split, one sentence per line.
    # Short sentences are dropped and each split is capped (--dsize for train).
    for lang in langs:
        for dsplit in ["train", "val", "test"]:
            dataset[dsplit][lang] = defaultdict(list)
            with open(f"{DATA_DIR}/mono/{lang}/{dsplit}") as file:
                i = 0
                for line in file:
                    max_exam = args.dsize if dsplit == "train" else 5000
                    if len(line.split()) > 20 and i < max_exam:
                        dataset[dsplit][lang]["text"].append(line.strip())
                        dataset[dsplit][lang]["lang"].append(lang)
                        i += 1
                file.close()

    from datasets import Dataset
    d = defaultdict(dict)
    for lang in langs:
        for dsplit in ["train", "val", "test"]:
            d[lang][dsplit] = Dataset.from_dict(dataset[dsplit][lang])


    # ---- tokenizers -------------------------------------------------------
    # "custom" uses the per-language vocabulary trained by create_tokenizer.py,
    # anything else reuses the base model's shared vocabulary.
    tokenizer = defaultdict()
    for lang in langs:
        if args.vocab == "custom":
            if args.mname == "mbert":    
                tokenizer[lang] = transformers.PreTrainedTokenizerFast(tokenizer_file=f"{DATA_DIR}/tokens/{lang}.json")
                tokenizer[lang].pad_token = "[PAD]"
                tokenizer[lang].eos_token = "[PAD]"
                tokenizer[lang].sep_token = "[SEP]"
                tokenizer[lang].unk_token = "[UNK]"
                tokenizer[lang].cls_token = "[CLS]"
                tokenizer[lang].mask_token = "[MASK]"
                tokenizer[lang].model_max_length = 512
            else:
                tokenizer[lang] = transformers.AutoTokenizer.from_pretrained(f"{DATA_DIR}/tokenizer/{args.model}/{args.model.split('/')[-1]}/{args.dsize}/{lang}.json/")
        else:
            tokenizer[lang] = mtokenizer

    
    def preprocess(examples, tokenizer_, i):
        """Tokenize a batch and shift its ids into this language's id block.

        The per-language vocabularies are concatenated into one embedding
        matrix, so language i owns rows [30000*i, 30000*(i+1)).  With a shared
        vocabulary the caller passes i=0 and nothing is shifted.
        """
        inputs = [example for example in examples["text"]]
        model_inputs = tokenizer_(inputs, truncation=True, padding=True)#, padding=False
        model_inputs["input_ids"] = [list(map(lambda x: x+30000*i, inp_id)) for inp_id in model_inputs["input_ids"]]
        return model_inputs


    tokenized_data_train = defaultdict()
    tokenized_data_val = defaultdict()

    for i, lng in enumerate(langs):
        
        if args.vocab != "custom":
            tokenized_data_train[lng] = d[lng]["train"].map(preprocess, num_proc=1, batched=True, fn_kwargs={"tokenizer_": tokenizer[lng], "i":0})
            tokenized_data_val[lng] = d[lng]["val"].map(preprocess, num_proc=1, batched=True, fn_kwargs={"tokenizer_": tokenizer[lng], "i":0})
        else:
            tokenized_data_train[lng] = d[lng]["train"].map(preprocess, num_proc=1, batched=True, fn_kwargs={"tokenizer_": tokenizer[lng], "i":i})
            tokenized_data_val[lng] = d[lng]["val"].map(preprocess, num_proc=1, batched=True, fn_kwargs={"tokenizer_": tokenizer[lng], "i":i})

    # The collator does the dynamic masking; 20% is a bit above the usual 15%
    # because the model has to learn a new vocabulary as well.
    print(langs[0])
    data_collator = defaultdict()
    for lng in langs:
        data_collator[lng] = transformers.DataCollatorForLanguageModeling(
            tokenizer=tokenizer[langs[0]], 
            mlm=True, 
            mlm_probability=0.2
            )

    if args.model == "random":
        from transformers import AutoConfig, AutoModelForMaskedLM

        config = AutoConfig.from_pretrained("google-bert/bert-base-multilingual-cased")

        # config = AutoConfig.from_pretrained(vocab_size=len(tokenizer))

        mbert = transformers.AutoModelForMaskedLM.from_config(config)
        model = transformers.AutoModelForMaskedLM.from_config(config)
    else:
        mbert = transformers.AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
        model = transformers.AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)

    if args.vocab == "custom":
        def create_mbertEmbeddings(mbert, mtokenizer, tokenizer):
            print(tokenizer)
            print(len(tokenizer))
            res_emb = np.zeros((len(tokenizer), 768))
            for token, id in tokenizer.get_vocab().items():
                if args.mname == "mbert": 
                    res_emb[id] = mbert.bert.embeddings.word_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
                else:
                    res_emb[id] = mbert.model.embeddings.tok_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
            return res_emb
        embed = create_mbertEmbeddings(mbert, mtokenizer, tokenizer[langs[0]])
        model.config.vocab_size = embed.shape[0]
        model.model.embeddings.tok_embeddings = torch.nn.Embedding(num_embeddings=embed.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed).to(dtype=torch.float32))
        model.decoder = torch.nn.Linear(in_features=768, out_features=embed.shape[0], bias = True)
        model.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed))

    earlystop = transformers.EarlyStoppingCallback(early_stopping_patience = 3)

    import datetime
    ln = args.lang.replace(",", "_")

    def hptuning():
        
        def model_init(trial):
            return model

        trainingargs = transformers.TrainingArguments(output_dir="./test_trainer", bf16=True)

        trainer = transformers.Trainer(
            args=trainingargs,
            model_init=model_init,
            train_dataset=dataset_train,
            eval_dataset=dataset_val,
            data_collator=data_collator[langs[0]],
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics = preprocess_logits_for_metrics,
        )

        # Search space; the values hard-coded further down are the result of
        # an earlier run of this search.
        def hp_space(trial):
            return {
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 0.01, 0.1, log=True),
                "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [2,4,8,16]),
            }

        def compute_objective(metrics):
            return metrics["eval_accuracy"]

        best_run = trainer.hyperparameter_search(
            hp_space=hp_space,
            compute_objective=compute_objective,
            n_trials=30,               # how many trials to run
            direction="maximize",      # or "maximize" for metrics like accuracy/F1
            backend="optuna",          # "optuna", "ray", or "wandb"
        )

        print("Best hyperparameters found: ", best_run.hyperparameters)
        shutil.rmtree("./test_trainer")

    def trainmodel(model, output_dir, data_collator, dataset_train, dataset_val, lr, wd, resumefromckpt=None):
        """Run MLM training and return the trainer holding the best checkpoint."""
        training_args = transformers.TrainingArguments(
                output_dir=output_dir,
                eval_strategy="epoch",    # evaluate each `logging_steps` steps
                save_strategy="epoch",         # save model every `save_steps` steps
                fp16=True,
                num_train_epochs=args.epochs,            # number of training epochs, feel free to tweak
                per_device_train_batch_size=args.batch_size, # the training batch size, put it as high as your GPU memory fits
                # auto_find_batch_size = True if args.adapter else False,
                gradient_accumulation_steps=4,  # accumulating the gradients before updating the weights
                per_device_eval_batch_size=args.batch_size,  # evaluation batch size
                # eval_accumulation_steps = 24,
                # logging_steps=0.1,             # evaluate, log and save model checkpoints every 1000 step
                # save_steps=0.1,
                warmup_ratio=0.1,                # warmup the learning rate for the first 10% steps of training
                learning_rate=lr,             # the initial learning rate for AdamW
                weight_decay=wd,                # strength of weight decay
                load_best_model_at_end=True,  # whether to load the best model (in terms of loss) at the end of training
                save_total_limit=2,   
                metric_for_best_model="accuracy",        # whether you don't have much space so you let only 3 model weights saved in the disk
                label_names=["labels"],
                remove_unused_columns=False,
                save_safetensors=False if args.lora else True,
                # optim="grokadamw",

        )

        trainer = transformers.Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=dataset_train,
            eval_dataset=dataset_val,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics = preprocess_logits_for_metrics,
            callbacks = [earlystop] if earlystop else None,
        )

        trainer.train(args.resumefromckpt)
        print(trainer.get_num_trainable_parameters())
        return trainer

    # Languages are trained jointly: concatenate and shuffle them into one set.
    overall_df = pd.concat([pd.DataFrame(tokenized_data_train[lng]) for lng in langs]) 
    dataset_train = Dataset.from_pandas(overall_df)

    overall_df_val = pd.concat([pd.DataFrame(tokenized_data_val[lng]) for lng in langs]) 
    dataset_val = Dataset.from_pandas(overall_df_val)

    print(dataset_train)
    dataset_train = dataset_train.shuffle()
    dataset_train = dataset_train.remove_columns(["text", "lang"])

    dataset_val = dataset_val.shuffle()
    dataset_val = dataset_val.remove_columns(["text", "lang"])

    if not args.lora:
        output_dir = f"""{RUNS_DIR}/{ln}/{args.mname}/{args.embed}/{args.vocab}/{args.train}/adapter_False/{args.dsize}/train_dense_False/{args.exp_name}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""
    else:
        output_dir = f"""{RUNS_DIR}/{ln}/{args.mname}/{args.embed}/{args.vocab}/{args.train}/adapter_False/{args.dsize}/train_dense_False/{args.exp_name}_{args.r}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""

    import sys
    import os

    # Record where this run writes to, together with the command line that
    # produced it, so the eval scripts can be pointed at the right directory.
    if not os.path.exists(f"./{ln}"): os.mkdir(f"./{ln}")

    with open(f"./{ln}/model_path", "w") as file:
        print(output_dir, file=file)
        print(sys.argv[1:], file=file)
        file.close()

    # ---- LoRA -------------------------------------------------------------
    # Low-rank updates on the attention and feed-forward projections; alpha is
    # kept at r/2 so the effective scaling stays constant across ranks.
    if args.lora:
        config = LoraConfig(
            task_type="TOKEN_CLS",
            r=int(args.r),
            lora_alpha=int(args.r)/2,
            target_modules=["key", "query", "value", "dense", "Wqkv"],  # Specify the target modules for LoRA
            # exclude_modules=exclude_modules,
            lora_dropout=0.01,
        )

        lora_model = LoraModel(model, config, "default")

    model_fin = model.to(device="cuda") if not args.lora else lora_model.to(device="cuda")
    print(model_fin)

    for name, param in model_fin.named_parameters():
        print(name, param.requires_grad)

    if args.hp_tuning: 
        hptuning()
    else:
        # Best values found by hptuning() for each of the two setups.
        if args.lora:
            lr = 0.0009780
            wd = 0.0941
        else:
            lr = 0.000526
            wd = 0.0454
        if args.output_dir is not None:
            output_dir = args.output_dir
        # if len(os.listdir(output_dir)) > 0:
        #     print(f"Resuming from checkpoint")
        #     trainer = trainmodel(model_fin, output_dir, data_collator[langs[0]], dataset_train, dataset_val, lr=lr, wd=wd, resumefromckpt=True)
        # else:
        trainer = trainmodel(model_fin, output_dir, data_collator[langs[0]], dataset_train, dataset_val, lr=lr, wd=wd, resumefromckpt=False)


        # LoRA weights are folded back into the backbone so the saved model can
        # be loaded by the eval scripts like any other checkpoint.
        if args.lora:
            model_res = trainer.model.merge_and_unload()
            model_res.save_pretrained(os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}/adapter_False/{args.dsize}/""", f"best_{args.seed}/train_dense_False/{args.exp_name}_{args.r}/"))
        else:
            trainer.model.save_pretrained(os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}/adapter_False/{args.dsize}/""", f"best_{args.seed}/train_dense_False/{args.exp_name}/"))
            torch.save(trainer.model, os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}/adapter_False/{args.dsize}/best_{args.seed}/train_dense_False/{args.exp_name}/model.bin"""))

    # The best model has been copied out already, so the per-epoch checkpoints
    # (which are large) can go.
    for fil in os.listdir(output_dir):
        if fil.startswith("check"):
            shutil.rmtree(os.path.join(output_dir, fil))


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)

