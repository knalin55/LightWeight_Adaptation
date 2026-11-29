"""Downstream NER evaluation on WikiAnn.

Freezes the adapted encoder, fine-tunes only the token-classification head (and
the LM head for the projection-layer variant), searches for learning rate,
weight decay and batch size with Optuna, and appends the test scores of the
best run to the results file.
"""

from paths import DATA_DIR, HF_CACHE_DIR, RESULTS_DIR, EVAL_LOG_DIR

from collections import defaultdict
import re
import transformers
# transformers.seed_everything(0)
dataset = defaultdict(dict)
# Older torch builds lack the dtype that recent transformers releases look
# up at import time; alias it so the import does not fail.
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    setattr(torch, "float8_e8m0fnu", torch.float32)
import torch
import numpy as np
from safetensors.torch import load_file
import os 
import random

import random
import re
from datasets import load_dataset
import random
from collections import defaultdict
import evaluate
import re
import transformers


random.seed(0)

def seed_everything(seed=42):
    """Seed every RNG in play and make cuDNN deterministic."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
import torch.nn as nn


class ModernBertEmbeddingsCustom(nn.Module):
    """
    Same as BertEmbeddings with a tiny tweak for positional embeddings indexing.
    """

    def __init__(self, config, adapter=False):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)
        self.dropout = nn.Dropout(config.embedding_dropout)
        self.relu = nn.GELU()
        self.extra_projection = nn.Linear(config.hidden_size, config.hidden_size,
                                            )  
        
    def forward(
        self, input_ids: torch.LongTensor | None = None, inputs_embeds: torch.Tensor | None = None
    ) -> torch.Tensor:
        if inputs_embeds is not None:

            hidden_states = inputs_embeds + self.relu(self.extra_projection((inputs_embeds)))
        else:
            hidden_states = self.tok_embeddings(input_ids) + self.relu(self.extra_projection(self.tok_embeddings(input_ids)))

        hidden_states = self.dropout(self.LayerNorm(hidden_states))


        return hidden_states

def align_labels_with_tokens(labels, word_ids):
    """Spread word-level NER tags over the subwords of each word.

    Special tokens get -100 so the loss ignores them, and a B-XXX tag is turned
    into I-XXX on the continuation subwords of the same word.
    """
    new_labels = []
    current_word = None
    for word_id in word_ids:
        if word_id != current_word:
            # Start of a new word!
            current_word = word_id
            label = -100 if word_id is None else labels[word_id]
            new_labels.append(label)
        elif word_id is None:
            # Special token
            new_labels.append(-100)
        else:
            # Same word as previous token
            label = labels[word_id]
            # If the label is B-XXX we change it to I-XXX
            if label % 2 == 1:
                label += 1
            new_labels.append(label)

    return new_labels


import argparse
parser = argparse.ArgumentParser()

parser.add_argument("--mname", default="mmbert", type=str, help="Path to the embedding file")
parser.add_argument("--lng", default=None, type=str, help="Path to the embedding file")
parser.add_argument("--dsize", default=None, type=str, help="Path to the embedding file")
parser.add_argument("--mpath", default=None, type=str, help="Path to the model")
parser.add_argument("--exp", default=None, type=str, help="Experiment type")
parser.add_argument("--vocab", default=None, type=str, help="Experiment type")

def init_model(mname, mpath, exp, id2label, label2id, device_map="cuda:0"):
    """Load the adapted checkpoint with a fresh token-classification head.

    lwadapt       projection-layer model: the custom embedding module has to be
                  rebuilt before the weights will load into it
    adapter       base model plus a saved language adapter
    cpt / lora    a plain checkpoint, LoRA weights already merged
    """
    if exp == "lwadapt":
        model_name = mpath
        model = transformers.AutoModelForTokenClassification.from_pretrained(model_name, ignore_mismatched_sizes=True, id2label=id2label, label2id=label2id, device_map=device_map)
        model.model.embeddings = ModernBertEmbeddingsCustom(model.model.config, adapter=False)
        mstate_dict = load_file(os.path.join(model_name, "model.safetensors"))
        model.load_state_dict(mstate_dict, strict=False)
        return model
    
    elif exp == "adapter":
        if args.vocab == "custom":
            model = transformers.AutoModelForTokenClassification.from_pretrained("jhu-clsp/mmbert-base", cache_dir=HF_CACHE_DIR, vocab_size=30000, ignore_mismatched_sizes=True, id2label=id2label, label2id=label2id, device_map=device_map)
            model.config.vocab_size = 30000
        else:
            model = transformers.AutoModelForTokenClassification.from_pretrained("jhu-clsp/mmbert-base", cache_dir=HF_CACHE_DIR, id2label=id2label, label2id=label2id, device_map=device_map)
        adapters.init(model)        
        model.load_adapter(mpath, config="seq_bn_inv", load_as="lang_adapter", set_active=True)
        params = load_file(os.path.join(mpath, "model.safetensors"))
        model.load_state_dict(params, strict=False)
        return model
    
    elif exp == "cpt" or exp == "lora":
        model = transformers.AutoModelForTokenClassification.from_pretrained(mpath, ignore_mismatched_sizes=True, id2label=id2label, label2id=label2id, device_map=device_map)
        return model
    
    else:
        raise ValueError(f"Unknown experiment type: {exp}")


def main(args: argparse.Namespace) -> None:
    import transformers
    seed_everything(0)
    transformers.set_seed(0)
    
    mname = "mmbert"
    dsize_ = args.dsize
    langs = ["qu", "ga", "gd"]

    from collections import defaultdict

    tokenizer = defaultdict()
    if mname == "mbert":
        for lang in langs:
            tokenizer[lang] = transformers.PreTrainedTokenizerFast(tokenizer_file=f"{DATA_DIR}/tokens/{lang}.json")
            tokenizer[lang].pad_token = "[PAD]"
            tokenizer[lang].eos_token = "[PAD]"
            tokenizer[lang].sep_token = "[SEP]"
            tokenizer[lang].unk_token = "[UNK]"
            tokenizer[lang].cls_token = "[CLS]"
            tokenizer[lang].mask_token = "[MASK]"
            tokenizer[lang].model_max_length = 512
        mbert = transformers.BertForMaskedLM.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
        mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
    else: 
        for lang in langs:
            tokenizer[lang] = transformers.AutoTokenizer.from_pretrained(f"{DATA_DIR}/tokenizer/jhu-clsp/mmBERT-base/mmBERT-base/{dsize_}/{lang}.json")
        mtokenizer = transformers.AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base", cache_dir=HF_CACHE_DIR)
        mbert = transformers.AutoModelForMaskedLM.from_pretrained("jhu-clsp/mmBERT-base", cache_dir=HF_CACHE_DIR)

    # WikiAnn supplies the NER annotation for all three languages.
    ga = load_dataset("unimelb-nlp/wikiann", "ga")
    gd = load_dataset("unimelb-nlp/wikiann", "gd")
    qu = load_dataset("unimelb-nlp/wikiann", "qu")

    label_names = ga["train"].features["ner_tags"].feature.names

    def compute_metrics(eval_preds):
        """Span-level precision/recall/F1 via seqeval, ignoring -100 positions."""
        logits, labels = eval_preds
        predictions = np.argmax(logits, axis=-1)

        # Remove ignored index (special tokens) and convert to labels
        true_labels = [[label_names[l] for l in label if l != -100] for label in labels]
        true_predictions = [
            [label_names[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        all_metrics = metric.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": all_metrics["overall_precision"],
            "recall": all_metrics["overall_recall"],
            "f1": all_metrics["overall_f1"],
            "accuracy": all_metrics["overall_accuracy"],
        }



    import evaluate
    metric = evaluate.load("seqeval")

    raw_datasets = {"ga":ga, "gd":gd, "qu":qu}

    def tokenize_and_align_labels_ga(examples):
        tokenized_inputs = tokenizer["ga"](
            examples["tokens"], truncation=True, is_split_into_words=True
        )
        all_labels = examples["ner_tags"]
        new_labels = []
        for i, labels in enumerate(all_labels):
            word_ids = tokenized_inputs.word_ids(i)
            new_labels.append(align_labels_with_tokens(labels, word_ids))

        tokenized_inputs["labels"] = new_labels
        return tokenized_inputs

    def tokenize_and_align_labels_gd(examples):
        tokenized_inputs = tokenizer["gd"](
            examples["tokens"], truncation=True, is_split_into_words=True
        )
        all_labels = examples["ner_tags"]
        new_labels = []
        for i, labels in enumerate(all_labels):
            word_ids = tokenized_inputs.word_ids(i)
            new_labels.append(align_labels_with_tokens(labels, word_ids))

        tokenized_inputs["labels"] = new_labels
        return tokenized_inputs


    def tokenize_and_align_labels_qu(examples):
        tokenized_inputs = tokenizer["qu"](
            examples["tokens"], truncation=True, is_split_into_words=True
        )
        all_labels = examples["ner_tags"]
        new_labels = []
        for i, labels in enumerate(all_labels):
            word_ids = tokenized_inputs.word_ids(i)
            new_labels.append(align_labels_with_tokens(labels, word_ids))

        tokenized_inputs["labels"] = new_labels
        return tokenized_inputs


    def tokenize_and_align_labels_base(examples):
        tokenized_inputs = mtokenizer(
            examples["tokens"], truncation=True, is_split_into_words=True
        )
        all_labels = examples["ner_tags"]
        new_labels = []
        for i, labels in enumerate(all_labels):
            word_ids = tokenized_inputs.word_ids(i)
            new_labels.append(align_labels_with_tokens(labels, word_ids))

        tokenized_inputs["labels"] = new_labels
        return tokenized_inputs

    from collections import defaultdict

    tokenized_datasets = defaultdict()

    tokenized_datasets["ga"] = raw_datasets["ga"].map(
        tokenize_and_align_labels_ga,
        batched=True,
        remove_columns=raw_datasets["ga"]["train"].column_names,
    )
    tokenized_datasets["gd"] = raw_datasets["gd"].map(
        tokenize_and_align_labels_gd,
        batched=True,
        remove_columns=raw_datasets["gd"]["train"].column_names,
    )
    tokenized_datasets["qu"] = raw_datasets["qu"].map(
        tokenize_and_align_labels_qu,
        batched=True,
        remove_columns=raw_datasets["qu"]["train"].column_names,
    )


    tokenized_datasets_base = defaultdict()

    for lng in ["ga", "gd", "qu"]:
        tokenized_datasets_base[lng] = raw_datasets[lng].map(
            tokenize_and_align_labels_base,
            batched=True,
            remove_columns=raw_datasets[lng]["train"].column_names,
        )

    # Only the projection-layer models have their own vocabulary; everything else
    # is evaluated with the base tokenizer.
    tokenized_datasets_fin = tokenized_datasets_base[args.lng] if not args.exp == "lwadapt" else tokenized_datasets[args.lng]

    import evaluate

    metric = evaluate.load("seqeval")
    label_names = raw_datasets["ga"]["train"].features["ner_tags"].feature.names
    labels = raw_datasets["ga"]["train"][0]["ner_tags"]
    labels = [label_names[i] for i in labels]

    id2label = {i: label for i, label in enumerate(label_names)}
    label2id = {v: k for k, v in id2label.items()}
    from transformers import TrainingArguments

    earlystop = transformers.EarlyStoppingCallback(early_stopping_patience = 3)

    lng = args.mpath.split("/")[-9]
    seed = args.mpath.split("/")[-4]
    mname = "mmbert"
    exp = args.exp
    dsize = args.dsize


    logdir = f"{EVAL_LOG_DIR}/{exp}/{mname}/{dsize}/{args.lng}/{seed}/"

    import os 
    os.makedirs(logdir, exist_ok=True)

    print(logdir)
    import shutil

    data_collator = transformers.DataCollatorForTokenClassification(tokenizer=mtokenizer if args.exp != "lwadapt" else tokenizer[args.lng])


    def finetune(model, lr, wd, bs):
        """Train the classification head and return the best checkpoint."""
        trainingargs = transformers.TrainingArguments(
            logdir,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=lr,
            num_train_epochs=25,
            weight_decay=wd,
            per_device_train_batch_size=bs,
            per_device_eval_batch_size=bs,
            load_best_model_at_end = True,
            save_total_limit=3,   
            metric_for_best_model="eval_f1"
        )

        trainer = transformers.Trainer(
            model=model.to(device="cuda"),
            args=trainingargs,
            train_dataset=tokenized_datasets_fin["train"],
            eval_dataset=tokenized_datasets_fin["validation"],
            data_collator=data_collator,
            callbacks = [earlystop] if earlystop else None,
            compute_metrics=compute_metrics,
            tokenizer=tokenizer[args.lng] if args.exp == "lwadapt" else mtokenizer,
        )
        trainer.train()

        return trainer


    # The encoder stays frozen: only the new classification head (and, for the
    # projection-layer models, the LM head) is trained, so the score measures
    # the quality of the adapted representations rather than of fine-tuning.
    model = init_model(mname, args.mpath, args.exp, id2label=id2label, label2id=label2id,)

    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    # if args.exp == "lwadapt":
    #     for param in model.head.parameters():
    #         param.requires_grad = True

    def hp_tuning(model):
        """Search learning rate, weight decay and batch size with Optuna."""

        def model_init(trial):
            return model

        trainingargs = transformers.TrainingArguments(output_dir=os.path.join(logdir, "hptuner"), bf16=True)

        trainer = transformers.Trainer(
            args=trainingargs,
            model_init=model_init,
            train_dataset=tokenized_datasets_fin["train"],
            eval_dataset=tokenized_datasets_fin["validation"],
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        def hp_space(trial):
            return {
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-1, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 0.001, 0.1, log=True),
                "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [2,4,8,16]),
            }

        def compute_objective(metrics):
            return metrics["eval_f1"]

        best_run = trainer.hyperparameter_search(
            hp_space=hp_space,
            compute_objective=compute_objective,
            n_trials=30,               # how many trials to run
            direction="maximize",      # or "maximize" for metrics like accuracy/F1
            backend="optuna",          # "optuna", "ray", or "wandb"
        )

        print("Best hyperparameters found: ", best_run.hyperparameters)

        return best_run.hyperparameters

    best_hp = hp_tuning(model)
    # best_hp = {'learning_rate': 8.163358350301713e-05, 'weight_decay': 0.023032249056161715, 'per_device_train_batch_size': 4}
    lr = best_hp["learning_rate"]
    wd = best_hp["weight_decay"]
    bs = best_hp["per_device_train_batch_size"]
    
    import shutil
    try:
        shutil.rmtree(os.path.join(logdir, "hptuner"))
    except OSError as e:
        print("Error: %s - %s." % (e.filename, e.strerror))

    trainer = finetune(model, lr, wd, bs)

    model_ = trainer.model

    eval_datasets = tokenized_datasets_fin

    for eval_lng in [args.lng]:
        outs = []
        # Scored one sentence at a time, then padded into a single batch so the
        # metric sees the same shape it would get from the Trainer.
        for inp, att in zip(eval_datasets["test"]["input_ids"], eval_datasets["test"]["attention_mask"]):
            outs.append(model_.to(device="cuda")(input_ids=torch.asarray([inp]).to(device="cuda"), attention_mask=torch.asarray([att]).to(device="cuda")).logits[0])
        print(f"Scores for {eval_lng}:")
        scores = compute_metrics((torch.nn.utils.rnn.pad_sequence(outs, batch_first=True, padding_value=-100).cpu().detach().numpy(), eval_datasets["test"]["labels"]))
        with open(f"{RESULTS_DIR}/eval_results_ner_{args.exp}", "a") as file:
            print(args.mpath, file=file)
            print(scores, file=file)
            print("\n", file=file)
            print("*"*10, file=file)
            file.close()        
    import shutil
    try:
        shutil.rmtree(logdir)
    except OSError as e:
        print("Error: %s - %s." % (e.filename, e.strerror))

    
if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    if args.exp == "adapter":
        import adapters
    main(args)



