"""Steer the projection layer towards a teacher model using parallel data.

Trains the projection layer of ``--proj_ln1`` (the low-resource language) so
that its embedding output matches the frozen ``--proj_ln2`` teacher on the
English side of a parallel corpus, combining the MLM loss with a cosine or MSE
alignment loss.
"""

from paths import DATA_DIR, HF_CACHE_DIR, RUNS_DIR, MODELS_DIR

from collections import defaultdict
dataset = defaultdict(dict)
import argparse
import pandas as pd 
from gensim.models import FastText
from utils_copy import create_embeddings, create_mbertEmbeddings, freeze_emb, compute_metrics, preprocess_logits_for_metrics
import transformers
import shutil
import re
import numpy as np
# embed-muse/muse-avg, model, train-full/partial/invert, lang, 
from utils_modelparts import get_subnet_constructor, NICECouplingBlock, Activation_Function_Class, BertEmbeddingsCustom, EnglishEmbeddingLossTrainer, CustomDataCollatorForLanguageModeling
CUDA_LAUNCH_BLOCKING=1
parser = argparse.ArgumentParser()

parser.add_argument("--embed_path", default=None, type=str, help="Path to the embedding file")
parser.add_argument("--embed", default=None, type=str, help="Which embedding to use: mbert/fasttext/muse/muse_swapped/isovec")
parser.add_argument("--vocab", default=None, type=str, help="custom/mbert")
parser.add_argument("--train", default="full", type=str, help="full/partial/inverse")
parser.add_argument("--model", default="google-bert/bert-base-multilingual-cased", type=str, help="Which model to use as base model")
parser.add_argument("--batch_size", default=24, type=int, help="Batch Size")
parser.add_argument("--epochs", default=50, type=int, help="No. of Epochs")
parser.add_argument("--seed", default=0, type=int, help="No. of Epochs")
#parser.add_argument("--train", default=None, type=str, help="Type of training - full/partial-emb/partial-nonemb") # partial emb: Training only embeddings. Weight tying is constant
parser.add_argument("--lang1", default="ga", type=str, help="Languages")
parser.add_argument("--lang2", default="en", type=str, help="Languages")
parser.add_argument("--resumefromckpt", default=None, type=str, help="Random embeddings")
parser.add_argument("--debug", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--lora", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--pretrained", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--adapter", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--dsize", default=5000, type=int, help="Size of the dataset")
parser.add_argument("--mbertft_dsize", default=None, type=int, help="Size of the dataset")
parser.add_argument("--proj_ln1", default=None, type=str, help="Size of the dataset")
parser.add_argument("--proj_ln2", default=None, type=str, help="Size of the dataset")
parser.add_argument("--st_loss", default="cosine", type=str, help="Size of the dataset")
def main(args: argparse.Namespace) -> None:
    import transformers
    
    transformers.set_seed(args.seed)
    
    if args.model == "random":
        mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
    else:
        if args.pretrained:
            mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
        else:
            mtokenizer = transformers.AutoTokenizer.from_pretrained(args.model, cache_dir=HF_CACHE_DIR)

    import torch

    for lang in [args.lang1]:
        for dsplit in ["val", "test"]:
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
    for dsplit in ["val", "test"]:
        d[args.lang1][dsplit] = Dataset.from_dict(dataset[dsplit][args.lang1])

    # ---- parallel data ----------------------------------------------------
    # Sentence-aligned files: line n of one is the translation of line n of the
    # other, which is what makes the alignment loss meaningful.
    parallel_dataset = defaultdict(list)

    with open(f"{DATA_DIR}/parallel/{args.lang2}-{args.lang1}/{args.lang1}") as file1:
        with open(f"{DATA_DIR}/parallel/{args.lang2}-{args.lang1}/{args.lang2}") as file2:
            i = 0
            for line1, line2 in zip(file1, file2):
                max_exam = args.dsize 
                if len(line1.split()) > 20 and len(line2.split()) > 20 and i < max_exam:
                    parallel_dataset[f"{args.lang1}"].append(line1.strip())
                    parallel_dataset[f"{args.lang2}"].append(line2.strip())
                    i += 1
            file1.close()
            file2.close()

    
    d = defaultdict(dict)
    for dsplit in ["val", "test"]:
        d[args.lang1][dsplit] = Dataset.from_dict(dataset[dsplit][args.lang1])

    train_par_d = Dataset.from_dict(parallel_dataset)

    tokenizer = defaultdict()
    for lang in [args.lang1, args.lang2]:
        if args.vocab == "custom":
            tokenizer[lang] = transformers.PreTrainedTokenizerFast(tokenizer_file=f"{DATA_DIR}/tokens/{lang}.json")
            tokenizer[lang].pad_token = "[PAD]"
            tokenizer[lang].eos_token = "[PAD]"
            tokenizer[lang].sep_token = "[SEP]"
            tokenizer[lang].unk_token = "[UNK]"
            tokenizer[lang].cls_token = "[CLS]"
            tokenizer[lang].mask_token = "[MASK]"
        elif args.vocab == "mix":
            tokenizer[lang] = transformers.PreTrainedTokenizerFast(tokenizer_file=f"{DATA_DIR}/tokens/br_ga_cy.json")
            tokenizer[lang].pad_token = "[PAD]"
            tokenizer[lang].eos_token = "[PAD]"
            tokenizer[lang].sep_token = "[SEP]"
            tokenizer[lang].unk_token = "[UNK]"
            tokenizer[lang].cls_token = "[CLS]"
            tokenizer[lang].mask_token = "[MASK]"
        else:
            tokenizer[lang] = mtokenizer

    
    def preprocess(examples, tokenizer_, i):
        """Tokenize monolingual text, shifting ids into language block i."""
        inputs = [example for example in examples["text"]]
        model_inputs = tokenizer_(inputs, truncation=True, max_length=512)#, padding=False
        model_inputs["input_ids"] = [list(map(lambda x: x+30000*i, inp_id)) for inp_id in model_inputs["input_ids"]]
        return model_inputs

    def preprocess_parallel(examples, tokenizer1, tokenizer2, i):
        """Tokenize both sides of the parallel corpus.

        The target-language ids become the model input; the English ids ride
        along as "en_input_ids" for the teacher to embed.
        """
        inputs1 = [example for example in examples[args.lang1]]
        inputs2 = [example for example in examples[args.lang2]]
        model_inputs = tokenizer1(inputs1, truncation=True, max_length=512)#, padding=False
        model_inputs["input_ids"] = [list(map(lambda x: x+30000*i, inp_id)) for inp_id in model_inputs["input_ids"]]
        
        en_inputs = tokenizer2(inputs2, truncation=True, max_length=512)#, padding=False
        model_inputs["en_input_ids"] = en_inputs["input_ids"]
        
        return model_inputs



        
    tokenized_data_val = defaultdict()       
    tokenized_data_val[args.lang1] = d[args.lang1]["val"].map(preprocess, num_proc=1, batched=True, fn_kwargs={"tokenizer_": tokenizer[args.lang1], "i":0})


    tokenized_data_train = train_par_d.map(preprocess_parallel, num_proc=1, batched=True, fn_kwargs={"tokenizer1": tokenizer[args.lang1], "tokenizer2": tokenizer[args.lang2], "i":0})

    dataset_train = tokenized_data_train.shuffle()
    dataset_train = dataset_train.remove_columns(["en", "ga"])



    overall_df_val = pd.concat([pd.DataFrame(tokenized_data_val[lng]) for lng in [args.lang1]]) 
    dataset_val = Dataset.from_pandas(overall_df_val)

    dataset_val = dataset_val.shuffle()
    dataset_val = dataset_val.remove_columns(["text", "lang"])

    data_collator = CustomDataCollatorForLanguageModeling(
        tokenizer=tokenizer[args.lang1], 
        mlm=True, 
        mlm_probability=0.2,
        en_tokenizer = tokenizer[args.lang2]
        
        )


    train_dense = True 

    if args.pretrained:
        mbert = transformers.AutoModelForMaskedLM.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
    else:
        mbert = transformers.AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
    
    # model1 is the student whose projection layer is trained; model2 is the
    # frozen teacher that supplies the target embeddings.
    model1 = transformers.AutoModelForMaskedLM.from_pretrained(args.proj_ln1, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
    model1.bert.embeddings = BertEmbeddingsCustom(model1.bert.config, adapter=False)

    model2 = transformers.AutoModelForMaskedLM.from_pretrained(args.proj_ln2, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
    model2.bert.embeddings = BertEmbeddingsCustom(model2.bert.config, adapter=False)

    from safetensors.torch import load_file
    import os 

    mstate_dict = load_file(os.path.join(args.proj_ln1, "model.safetensors"))
    mstate_dict["cls.predictions.bias"] = model1.cls.predictions.bias.data
    model1.load_state_dict(mstate_dict, strict=True)

    mstate_dict2 = load_file(os.path.join(args.proj_ln2, "model.safetensors"))
    mstate_dict2["cls.predictions.bias"] = model2.cls.predictions.bias.data
    model2.load_state_dict(mstate_dict2, strict=False)

    model2.cls.predictions.decoder.bias.data = mstate_dict2["cls.predictions.decoder.bias"]
    model2.cls.predictions.decoder.weight.data = mstate_dict2["cls.predictions.decoder.weight"]
    model2.bert.embeddings.extra_projection.weight.data = mstate_dict2["bert.embeddings.extra_projection.weight"]
    model2.bert.embeddings.extra_projection.bias.data = mstate_dict2["bert.embeddings.extra_projection.bias"]
    model2.cls.predictions.transform.dense.weight.data = mstate_dict2["cls.predictions.transform.dense.weight"]
    model2.cls.predictions.transform.dense.bias.data = mstate_dict2["cls.predictions.transform.dense.bias"]
    model2.bert.embeddings.word_embeddings.weight.data = mstate_dict2["bert.embeddings.word_embeddings.weight"]

    def create_mbertEmbeddings(mbert, mtokenizer, tokenizer):
        """Embed the custom vocabulary by averaging the base model's subword vectors."""
        print(tokenizer)
        print(len(tokenizer))
        res_emb = np.zeros((len(tokenizer), 768))
        for token, id in tokenizer.get_vocab().items():
            try: 
                res_emb[id] = mbert.bert.embeddings.word_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
            except:
                res_emb[id] = mbert.model.embeddings.tok_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
        return res_emb

    embed = create_mbertEmbeddings(mbert, mtokenizer, tokenizer[args.lang1])
    model_name = "mbert" if re.search("multilingual|mbert", args.model) is not None else args.model.split("/")[-1].split("-")[0].lower()

    model1.bert.embeddings.word_embeddings = torch.nn.Embedding(num_embeddings=embed.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed).to(dtype=torch.float32))
    model1.config.vocab_size = embed.shape[0]
    model1.cls.predictions.decoder = torch.nn.Linear(in_features=768, out_features=embed.shape[0], bias = True)
    model1.cls.predictions.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed))
    # Freeze everything, then re-enable just the projection on both sides of the
    # model - that pair of matrices is all this script trains.
    for params in model1.parameters():
        params.requires_grad = False

    model1.bert.embeddings.extra_projection.weight.requires_grad = True
    model1.bert.embeddings.extra_projection.bias.requires_grad = True
    model1.cls.predictions.transform.dense.weight.requires_grad = True
    model1.cls.predictions.transform.dense.bias.requires_grad = True



    embed2 = create_mbertEmbeddings(mbert, mtokenizer, tokenizer[args.lang1])
    model2.bert.embeddings.word_embeddings = torch.nn.Embedding(num_embeddings=embed2.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed2).to(dtype=torch.float32))
    model2.config.vocab_size = embed2.shape[0]
    model2.cls.predictions.decoder = torch.nn.Linear(in_features=768, out_features=embed2.shape[0], bias = True)
    model2.cls.predictions.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed2))
    for params in model2.parameters():
        params.requires_grad = False


    print(tokenizer[args.lang1])
    print(model1)
    print(model2)


    # earlystop = transformers.EarlyStoppingCallback(early_stopping_patience = 10)
    earlystop = None

    learning_rate = 0.00041
    weight_decay = 0.024

    import datetime
    ln = args.lang1.replace(",", "_") + "_" + args.lang2.replace(",", "_")

    output_dir = f"""{RUNS_DIR}/lora_acl/{ln}/{model_name}/{args.embed}/{args.vocab}/{args.train}/{args.dsize}/train_dense_{train_dense}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""

    import sys
    import os

    if not os.path.exists(f"./{ln}"): os.mkdir(f"./{ln}")

    with open(f"./{ln}/model_path", "w") as file:
        print(output_dir, file=file)
        print(sys.argv[1:], file=file)
        file.close()


    model_fin = model1.to(device="cuda") 

    training_args = transformers.TrainingArguments(
            output_dir=output_dir,
            eval_strategy="epoch",    # evaluate each `logging_steps` steps
            save_strategy="epoch",         # save model every `save_steps` steps
            fp16=True,
            num_train_epochs=args.epochs,            # number of training epochs, feel free to tweak
            per_device_train_batch_size=args.batch_size, # the training batch size, put it as high as your GPU memory fits
            auto_find_batch_size = True if args.adapter else False,
            gradient_accumulation_steps=4,  # accumulating the gradients before updating the weights
            per_device_eval_batch_size=16,  # evaluation batch size
            # eval_accumulation_steps = 24,
            # logging_steps=0.1,             # evaluate, log and save model checkpoints every 1000 step
            # save_steps=0.1,
            warmup_ratio=0.1,                # warmup the learning rate for the first 10% steps of training
            learning_rate=learning_rate,             # the initial learning rate for AdamW
            weight_decay=weight_decay,                # strength of weight decay
            load_best_model_at_end=True,  # whether to load the best model (in terms of loss) at the end of training
            save_total_limit=2,   
            metric_for_best_model="accuracy",        # whether you don't have much space so you let only 3 model weights saved in the disk
            label_names=["labels"],
            remove_unused_columns=False,
            eval_on_start=True,
            
            # optim="grokadamw",

    )

    teacher_model = model2.to(device="cuda")

    trainer = EnglishEmbeddingLossTrainer(
        model=model_fin,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset_train,
        eval_dataset=dataset_val,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics = preprocess_logits_for_metrics,
        callbacks = [earlystop] if earlystop else None,
        teacher_model = teacher_model,
        tokenizer_en = tokenizer[args.lang2],
        processing_class = tokenizer[args.lang1],
        st_loss = args.st_loss
    )
    
    trainer.train()


    trainer.model.save_pretrained(os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}//{args.dsize}""", f"best_{args.seed}/train_dense_{train_dense}/"))
    torch.save(trainer.model, os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}//{args.dsize}/best_{args.seed}/train_dense_{train_dense}/model.bin"""))

    # Drop the per-epoch checkpoints; the best model was saved above.
    for fil in os.listdir(output_dir):
        if fil.startswith("check"):
            shutil.rmtree(os.path.join(output_dir, fil))

    


    dest = "/".join(output_dir.replace(f"{RUNS_DIR}/lora_acl", f"{MODELS_DIR}/lora_acl").split("/")[:-1])
    shutil.move(output_dir, dest)

if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
