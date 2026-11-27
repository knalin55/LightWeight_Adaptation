"""Continued pretraining with an extra embedding projection layer.

The main method: a single linear layer (optionally a NICE coupling block) is
inserted into the embedding module and initialised from the transpose of the
LM head's dense layer.  ``--train inverse`` freezes everything except that
projection and its counterpart in the output head, so adaptation to a new
language costs one matrix instead of a full model.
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
# from peft import LoraModel, LoraConfig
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
parser.add_argument("--resumefromckpt", default=None, type=str, help="Random embeddings")
parser.add_argument("--debug", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--lora", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--pretrained", default=False, action="store_true", help="Random embeddings")
parser.add_argument("--dsize", default=500000, type=int, help="Size of the dataset")
parser.add_argument("--adapter", default=False, action="store_true", help="Size of the dataset")
parser.add_argument("--proj_layer", default=False, action="store_true", help="Size of the dataset")

from transformers.activations import get_activation
from transformers import BertModel, BertConfig, ModernBertConfig
import torch.nn as nn
import torch


class Activation_Function_Class(nn.Module):
    """
    Implementation of various activation function.
    """

    def __init__(self, hidden_act):
        super().__init__()
        if hidden_act is None:
            self.f = nn.Identity()
        elif hidden_act.lower() == "leakyrelu":
            self.f = nn.functional.leaky_relu
        else:
            self.f = get_activation(hidden_act.lower())

    def forward(self, x):
        return self.f(x)
    
def get_subnet_constructor(non_linearity, reduction_factor):
    """Return a factory for the two-layer bottleneck used inside a coupling block."""
    def subnet(dims_in, dims_out):
        return nn.Sequential(
            nn.Linear(dims_in, int(dims_in // reduction_factor)),
            Activation_Function_Class(non_linearity),
            nn.Linear(int(dims_in // reduction_factor), dims_out),
        )

    return subnet

class NICECouplingBlock(nn.Module):
    """Coupling Block following the NICE design."""

    def __init__(self, dims_in, dims_c=[], non_linearity="relu", reduction_factor=2, rev=False):
        super().__init__()
        self.rev = rev
        channels = dims_in[0][0]
        self.split_len1 = channels // 2
        self.split_len2 = channels - channels // 2

        assert all(
            [dims_c[i][1:] == dims_in[0][1:] for i in range(len(dims_c))]
        ), "Dimensions of input and one or more conditions don't agree."
        self.conditional = len(dims_c) > 0
        condition_length = sum([dims_c[i][0] for i in range(len(dims_c))])

        subnet_constructor = get_subnet_constructor(non_linearity, reduction_factor)
        self.F = subnet_constructor(self.split_len2 + condition_length, self.split_len1)
        self.G = subnet_constructor(self.split_len1 + condition_length, self.split_len2)

    def forward(self, x, c=[], ):
        x1, x2 = (x[:, :, : self.split_len1], x[:, :, self.split_len1 :])
        if not self.rev:
            x2_c = torch.cat([x2, *c], 1) if self.conditional else x2
            y1 = x1 + self.F(x2_c)
            y1_c = torch.cat([y1, *c], 1) if self.conditional else y1
            y2 = x2 + self.G(y1_c)
        else:
            x1_c = torch.cat([x1, *c], 1) if self.conditional else x1
            y2 = x2 - self.G(x1_c)
            y2_c = torch.cat([y2, *c], 1) if self.conditional else y2
            y1 = x1 - self.F(y2_c)

        return torch.cat((y1, y2), -1)

    def jacobian(self, x, rev=False):
        return 0

    def output_dims(self, input_dims):
        assert len(input_dims) == 1, "Can only use 1 input"
        return input_dims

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

class BertEmbeddingsCustom(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings."""

    def __init__(self, config, adapter=False):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.relu = nn.GELU()

        if not adapter:
            self.extra_projection = nn.Linear(config.hidden_size, config.hidden_size,
                                            )  # Example: a linear layer that doesn't update during training
        else:
            self.extra_projection = NICECouplingBlock(dims_in=[[config.hidden_size]], 
                                            )

        self.register_buffer(
            "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)), persistent=False
        )
        self.register_buffer(
            "token_type_ids", torch.zeros(self.position_ids.size(), dtype=torch.long), persistent=False
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        token_type_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        past_key_values_length: int = 0,
    ) -> torch.Tensor:
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]
        
        residual = True
        relu = True
        
        batch_size, seq_length = input_shape

        if position_ids is None:
            position_ids = self.position_ids[:, past_key_values_length : seq_length + past_key_values_length]

        # Setting the token_type_ids to the registered buffer in constructor where it is all zeros, which usually occurs
        # when its auto-generated, registered buffer helps users when tracing the model without passing token_type_ids, solves
        # issue #5664
        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                # NOTE: We assume either pos ids to have bsz == 1 (broadcastable) or bsz == effective bsz (input_shape[0])
                buffered_token_type_ids = self.token_type_ids.expand(position_ids.shape[0], -1)
                buffered_token_type_ids = torch.gather(buffered_token_type_ids, dim=1, index=position_ids)
                token_type_ids = buffered_token_type_ids.expand(batch_size, seq_length)
            else:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings

        position_embeddings = self.position_embeddings(position_ids)
        embeddings_0 = embeddings + position_embeddings
###########################################
        # embeddings = self.LayerNorm(embeddings_0)
        # embeddings_0 = self.dropout(embeddings)
###########################################
        embeddings = self.extra_projection(embeddings_0)
        
        if relu:
            embeddings = self.relu(embeddings)

        if residual:
            embeddings_1 = embeddings + embeddings_0

        else:
            embeddings_1 = embeddings
        embeddings = self.LayerNorm(embeddings_1)
        embeddings = self.dropout(embeddings)

        # embeddings_1 = self.extra_projection_0(embeddings_0)
        # embeddings_1 = self.relu(embeddings_1)
        # embeddings_1 = self.extra_projection_1(embeddings_1)
        # embeddings = embeddings_1 + embeddings_0
        # embeddings = self.LayerNorm(embeddings)
        # embeddings = self.dropout(embeddings)


        return embeddings

def main(args: argparse.Namespace) -> None:
    import transformers
    
    transformers.set_seed(args.seed)
    
    langs = [lng.strip() for lng in args.lang.split(",")]
    if args.model == "random":
        mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
    else:
        if args.pretrained:
            mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
        else:
            if "multilingual" in args.model.lower():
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
    
    train_dense = False if args.adapter else True
    
    if args.model == "random":
        from transformers import AutoConfig, AutoModelForMaskedLM

        config = AutoConfig.from_pretrained("google-bert/bert-base-multilingual-cased")

        # config = AutoConfig.from_pretrained(vocab_size=len(tokenizer))

        mbert = transformers.AutoModelForMaskedLM.from_config(config)
        model = transformers.AutoModelForMaskedLM.from_config(config)
    else:
        if args.pretrained:
            mbert = transformers.AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
        else:
            mbert = transformers.AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
        model = transformers.AutoModelForMaskedLM.from_pretrained(args.model, cache_dir=HF_CACHE_DIR, ignore_mismatched_sizes=True)
        if args.mname == "mbert":
            model.bert.embeddings = BertEmbeddingsCustom(model.bert.config, adapter=args.adapter)
        else:
            model.model.embeddings = ModernBertEmbeddingsCustom(model.model.config, adapter=args.adapter)

        # The projection added to the embeddings is the counterpart of the dense
        # layer in the LM head; with tie_weights they share parameters, otherwise
        # the projection is merely initialised from its transpose.
        tie_weights = False

        embedding_module = model.bert.embeddings if args.mname == "mbert" else model.model.embeddings
        projection_module = model.cls.predictions.transform.dense if args.mname == "mbert" else model.head.dense
        
        embedding_module_base = mbert.bert.embeddings if args.mname == "mbert" else mbert.model.embeddings
        projection_module_base = mbert.cls.predictions.transform.dense if args.mname == "mbert" else mbert.head.dense
        # 
        # model.bert.embeddings.extra_projection_0.weight.data = torch.eye(768) + torch.randn_like(model.bert.embeddings.extra_projection_0.weight)*0.1
        # model.bert.embeddings.extra_projection_1.weight.data = torch.eye(768) + torch.randn_like(model.bert.embeddings.extra_projection_1.weight)*0.1
        
        if tie_weights:
            embedding_module.extra_projection.weight = projection_module_base.weight
            embedding_module.extra_projection.bias = projection_module_base.bias
        else:
            # model.bert.embeddings.extra_projection.weight.data = torch.eye(768) + torch.randn_like(model.bert.embeddings.extra_projection.weight)*0.001
            # model.bert.embeddings.extra_projection_0.weight.data = torch.eye(768) + torch.randn_like(model.bert.embeddings.extra_projection_0.weight)*0.001
            # model.bert.embeddings.extra_projection_1.weight.data = torch.eye(768) + torch.randn_like(model.bert.embeddings.extra_projection_1.weight)*0.001
            if not args.adapter:
                embedding_module.extra_projection.weight.data = projection_module_base.weight.t().clone().detach()
                # embedding_module.extra_projection.weight.data = torch.eye(768) + torch.randn_like(embedding_module.extra_projection.weight)*0.001
            
        # embedding_module.word_embeddings.weight = mbert.bert.embeddings.word_embeddings.weight
        # Position and token-type tables are copied over unchanged (ModernBERT has
        # neither, hence the guard).
        try: 
            embedding_module.position_embeddings = mbert.bert.embeddings.position_embeddings
            embedding_module.token_type_embeddings = mbert.bert.embeddings.token_type_embeddings
        except AttributeError:
            pass
        
        if args.mname == "mmbert":
            embedding_module.LayerNorm.weight = embedding_module_base.norm.weight
            embedding_module.LayerNorm.bias = embedding_module_base.norm.bias

        else:
            embedding_module.LayerNorm.weight = embedding_module_base.LayerNorm.weight
            embedding_module.LayerNorm.bias = embedding_module_base.LayerNorm.bias

        import os
        import re

        if args.adapter:
            model.cls.predictions.transform.dense = NICECouplingBlock(dims_in=[[768]], rev=True) 

        # Continue from a projection trained in an earlier run instead of from
        # the initialisation above.
        if args.proj_model:
            proj_mbert = load_file(os.path.join(args.proj_model, "model.safetensors"))

            if args.adapter:
                for name, layer in model.named_parameters():
                    if re.search(r"[FG]+.\d", name) is not None:
                        layer.data = proj_mbert[name]
                # for name, layer in model.cls.predictions.transform.dense.named_parameters():
                #     layer.data = proj_mbert[name]
                    
            else:
            
                if train_dense:
                    model.cls.predictions.transform.dense.weight.data = proj_mbert["cls.predictions.transform.dense.weight"]
                    model.cls.predictions.transform.dense.bias.data = proj_mbert["cls.predictions.transform.dense.bias"]
            
                model.bert.embeddings.extra_projection.weight.data = proj_mbert["bert.embeddings.extra_projection.weight"]
                model.bert.embeddings.extra_projection.bias.data = proj_mbert["bert.embeddings.extra_projection.bias"]
            

            # model.cls.predictions.transform.dense.weight.data = proj_mbert["cls.predictions.transform.dense.weight"]
            # model.cls.predictions.transform.dense.bias.data = proj_mbert["cls.predictions.transform.dense.bias"]

        #### Testing weight tying 

        if tie_weights:
            model.post_init()
            model._tied_weights_keys= {'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight',
            'cls.predictions.decoder.bias': 'cls.predictions.bias',
            'cls.predictions.transform.dense.weight':'bert.embeddings.extra_projection.weight',
            'cls.predictions.transform.dense.bias': 'bert.embeddings.extra_projection.bias'}
            print(model.get_expanded_tied_weights_keys())
            model.tie_weights(recompute_mapping=True)

        # model.cls.predictions.transform.dense.weight = nn.Parameter(model.bert.embeddings.extra_projection.weight.t())
        # model.cls.predictions.transform.dense.weight.data = torch.linalg.inv(model.bert.embeddings.extra_projection.weight.data)
        # model.cls.predictions.transform.dense.bias.data = model.bert.embeddings.extra_projection.bias.data
    # embed = None
    # embed_ = args.embed.split("_")[0]
    
    # if not args.embed_path:
    #     if args.embed == "mbert" or args.embed == "bert" or args.embed == "mmbert" or args.embed == "xlm" or args.embed == "roberta" or args.embed == "random": 
    #         embed_ = "model_embed"
    #     else:
    #         embed_ = args.embed
            

    #     if args.vocab == "mbert" or args.vocab == "bert" or args.vocab == "xlm" or args.vocab == "roberta" or args.vocab == "mmbert": 
    #         vocab_ = "model_vocab"
    #     else:
    #         vocab_ = args.vocab


    #     if args.pretrained: model_name = "mbert"
    #     if args.embed is not None or args.vocab is not None: embed = create_embeddings(embed_, vocab_, langs, tokenizer, mtokenizer, mbert, avg=False, model_name=model_name)

    # else:
    #     embed = np.load(args.embed_path)
    #     model_name = "mbert" if re.search("multilingual|mbert", args.model) is not None else args.model.split("/")[-1].split("-")[0].lower()
    def create_mbertEmbeddings(mbert, mtokenizer, tokenizer):
        """Embed the custom vocabulary by averaging the base model's subword vectors."""
        print(len(tokenizer))
        res_emb = np.zeros((len(tokenizer), 768))
        for token, id in tokenizer.get_vocab().items():
            if args.mname == "mbert": 
                res_emb[id] = mbert.bert.embeddings.word_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
            else:
                res_emb[id] = mbert.model.embeddings.tok_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
        return res_emb
    embed = create_mbertEmbeddings(mbert, mtokenizer, tokenizer[langs[0]])
    model_name = args.mname
    # if not args.debug: model = freeze_emb(model, embed, args.train, model_name=model_name)
    
    # ---- what gets trained ------------------------------------------------
    # partial: body only, embeddings and projection frozen.
    # inverse: the opposite, only the projection layers are updated - this is
    #          the setting the method is about.
    # anything else: full fine-tuning.
    if args.train == "partial":
        model.bert.embeddings.word_embeddings = torch.nn.Embedding(num_embeddings=embed.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed).to(dtype=torch.float32))
        model.config.vocab_size = embed.shape[0]
        model.cls.predictions.decoder = torch.nn.Linear(in_features=768, out_features=embed.shape[0], bias = True)
        model.cls.predictions.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed))
        if args.proj_model:
            model.cls.predictions.decoder.bias.data = proj_mbert["cls.predictions.decoder.bias"]
        

        for params in model.parameters():
            params.requires_grad = True 

        for layer in model.bert.embeddings.parameters():
            layer.requires_grad = False
        
        
        model.bert.embeddings.word_embeddings.weight.requires_grad = False
        model.cls.predictions.decoder.weight.requires_grad = False
        model.cls.predictions.decoder.bias.requires_grad = False
        
        model.cls.predictions.transform.LayerNorm.weight.requires_grad = False
        model.cls.predictions.transform.LayerNorm.bias.requires_grad = False


        if args.adapter:
            for params in model.bert.embeddings.extra_projection.parameters():
                params.requires_grad = False
            
            for params in model.cls.predictions.transform.dense.parameters():
                params.requires_grad = False
        elif args.proj_layer:
            model.bert.embeddings.extra_projection.weight.requires_grad = False
            model.bert.embeddings.extra_projection.bias.requires_grad = False
            

            if tie_weights or train_dense: 
                if args.mname == "mbert":
                    model.cls.predictions.transform.dense.weight.requires_grad = False
                    model.cls.predictions.transform.dense.bias.requires_grad = False
                else:
                    model.head.dense.weight.requires_grad = False
                    model.head.dense.bias.requires_grad = False
        else:
            pass

        print(embed.shape)

    elif args.train == "inverse":

        model.config.vocab_size = embed.shape[0]
        
        if args.mname == "mbert":
            embedding_module.word_embeddings = torch.nn.Embedding(num_embeddings=embed.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed).to(dtype=torch.float32))
            model.cls.predictions.decoder = torch.nn.Linear(in_features=768, out_features=embed.shape[0], bias = True)
            model.cls.predictions.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed))
        else:
            embedding_module.tok_embeddings = torch.nn.Embedding(num_embeddings=embed.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed).to(dtype=torch.float32))
            model.decoder = torch.nn.Linear(in_features=768, out_features=embed.shape[0], bias = True)
            model.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed))
        

        for params in model.parameters():
            params.requires_grad = False

        
        if args.adapter:
            for params in model.bert.embeddings.extra_projection.parameters():
                params.requires_grad = True
            
            for params in model.cls.predictions.transform.dense.parameters():
                params.requires_grad = True
        else:
            embedding_module.extra_projection.weight.requires_grad = True
            embedding_module.extra_projection.bias.requires_grad = True
            if args.mname == "mbert":
                model.cls.predictions.transform.dense.weight.requires_grad = True
                model.cls.predictions.transform.dense.bias.requires_grad = True
            else:
                model.head.dense.weight.requires_grad = True

    else:
        model.bert.embeddings.word_embeddings = torch.nn.Embedding(num_embeddings=embed.shape[0], embedding_dim=768, _weight=torch.from_numpy(embed).to(dtype=torch.float32))
        model.config.vocab_size = embed.shape[0]
        model.cls.predictions.decoder = torch.nn.Linear(in_features=768, out_features=embed.shape[0], bias = True)
        model.cls.predictions.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embed))

        for params in model.parameters():
            params.requires_grad = True 


    print(tokenizer[langs[0]])
    print(model)

    earlystop = transformers.EarlyStoppingCallback(early_stopping_patience = 3)
    
    exclude_modules = ["word_embeddings","decoder"]

    # Training only the projection tolerates (and needs) a much larger step size
    # than full fine-tuning.
    if args.train == "inverse":
        learning_rate = 0.000526
        weight_decay = 0.0454
    else:
        learning_rate = 5e-5
        weight_decay = 0.01


    if args.lora:
        config = LoraConfig(
            task_type="TOKEN_CLS",
            r=64,
            lora_alpha=128,
            target_modules=["all-linear"],
            # exclude_modules=exclude_modules,
            lora_dropout=0.01,
        )

        lora_model = LoraModel(model, config, "default")

    import datetime
    ln = args.lang.replace(",", "_")

    # data_collator[langs[0]]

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
    
    def trainmodel(model, output_dir, data_collator, dataset_train, dataset_val):
        """Run MLM training and return the trainer holding the best checkpoint."""
        training_args = transformers.TrainingArguments(
                output_dir=output_dir,
                eval_strategy="epoch",    # evaluate each `logging_steps` steps
                save_strategy="epoch",         # save model every `save_steps` steps
                fp16=True,
                num_train_epochs=args.epochs,            # number of training epochs, feel free to tweak
                per_device_train_batch_size=args.batch_size, # the training batch size, put it as high as your GPU memory fits
                auto_find_batch_size = True if args.adapter else False,
                gradient_accumulation_steps=4,  # accumulating the gradients before updating the weights
                per_device_eval_batch_size=2,  # evaluation batch size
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
                remove_unused_columns=True,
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
        print(trainer.get_num_trainable_parameters())
        trainer.train(args.resumefromckpt)

        return trainer
    
    # True: train on all languages at once.  False: the sequential schedule
    # below, which swaps the projection and embedding weights between languages.
    combine_lng = True

    
    if combine_lng:
        overall_df = pd.concat([pd.DataFrame(tokenized_data_train[lng]) for lng in langs]) 
        dataset_train = Dataset.from_pandas(overall_df)

        overall_df_val = pd.concat([pd.DataFrame(tokenized_data_val[lng]) for lng in langs]) 
        dataset_val = Dataset.from_pandas(overall_df_val)

        print(dataset_train)
        dataset_train = dataset_train.shuffle()
        dataset_train = dataset_train.remove_columns(["text", "lang"])

        dataset_val = dataset_val.shuffle()
        dataset_val = dataset_val.remove_columns(["text", "lang"])

    else:
        dataset_train = defaultdict()
        dataset_val = defaultdict()
        for lng in langs:
            dataset_train[lng] = tokenized_data_train[lng]
            dataset_val[lng] = tokenized_data_val[lng]



    # dataset_train["ga"]

    output_dir = f"""{RUNS_DIR}/{ln}/{args.mname}/{args.embed}/{args.vocab}/{args.train}/adapter_{args.adapter}/{args.dsize}/train_dense_{train_dense}/{args.exp_name}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""
    # output_dir = f"""{MODELS_DIR}/mma-plm/{ln}/{args.embed}/{args.vocab}/{args.train}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""
    
    import sys
    import os

    # Record where this run writes to, together with the command line that
    # produced it, so the eval scripts can be pointed at the right directory.
    if not os.path.exists(f"./{ln}"): os.mkdir(f"./{ln}")

    with open(f"./{ln}/model_path", "w") as file:
        print(output_dir, file=file)
        print(sys.argv[1:], file=file)
        file.close()

    model_fin = model.to(device="cuda") if not args.lora else lora_model.to(device="cuda")

    print(model_fin)
    for name, param in model_fin.named_parameters():
        print(name, param.requires_grad)

    if combine_lng:
        # hptuning()
        trainer = trainmodel(model_fin, output_dir, data_collator[langs[0]], dataset_train, dataset_val)

########################################################
    else:
        switch_lang = True

        if args.proj_model:
            proj_mbert_ga = load_file(os.path.join(f"{MODELS_DIR}/projLayer/ga/mbert/custom/inverse/50000/best_17/train_dense_True/", "model.safetensors"))
            proj_mbert_cy = load_file(os.path.join(f"{MODELS_DIR}/projLayer/cy/mbert/custom/inverse/50000/best_17/train_dense_True/", "model.safetensors"))
        
        trainer = trainmodel(model_fin, output_dir, data_collator["ga"], Dataset.from_dict(dataset_train["ga"][:50000]), dataset_val["ga"])
        
        model_int = trainer.model.to(device="cuda")
        del trainer
        torch.cuda.empty_cache()
        model_int.cls.predictions.decoder.bias.data = proj_mbert_cy["cls.predictions.decoder.bias"]
        model_int.cls.predictions.decoder.weight.data = proj_mbert_cy["cls.predictions.decoder.weight"]
        model_int.bert.embeddings.extra_projection.weight.data = proj_mbert_cy["bert.embeddings.extra_projection.weight"]
        model_int.bert.embeddings.extra_projection.bias.data = proj_mbert_cy["bert.embeddings.extra_projection.bias"]
        model_int.cls.predictions.transform.dense.weight.data = proj_mbert_cy["cls.predictions.transform.dense.weight"]
        model_int.cls.predictions.transform.dense.bias.data = proj_mbert_cy["cls.predictions.transform.dense.bias"]
        model_int.bert.embeddings.word_embeddings.weight.data = proj_mbert_cy["bert.embeddings.word_embeddings.weight"]
        model_int.decoder.bias.data = proj_mbert_cy["decoder.bias"]
        model_int.decoder.weight.data = proj_mbert_cy["decoder.weight"]
        output_dir = f"""{RUNS_DIR}/lora_acl/cy/{model_name}/{args.embed}/{args.vocab}/{args.train}/100000/train_dense_{train_dense}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""
        for params in model_int.parameters():
            params.requires_grad = True 
        for layer in model_int.bert.embeddings.parameters():
            layer.requires_grad = False
        model_int.bert.embeddings.word_embeddings.weight.requires_grad = False
        model_int.cls.predictions.decoder.weight.requires_grad = False
        model_int.cls.predictions.decoder.bias.requires_grad = False
        model_int.cls.predictions.transform.LayerNorm.weight.requires_grad = False
        model_int.cls.predictions.transform.LayerNorm.bias.requires_grad = False
        model_int.bert.embeddings.extra_projection.weight.requires_grad = False
        model_int.bert.embeddings.extra_projection.bias.requires_grad = False
        if train_dense:
            model_int.cls.predictions.transform.dense.weight.requires_grad = False
            model_int.cls.predictions.transform.dense.bias.requires_grad = False
        trainer = trainmodel(model_int, output_dir, data_collator["cy"], Dataset.from_dict(dataset_train["cy"][:100000]), dataset_val["cy"])

        model_int = trainer.model.to(device="cuda")
        del trainer
        torch.cuda.empty_cache()

        model_int.cls.predictions.decoder.bias.data = proj_mbert_ga["cls.predictions.decoder.bias"]
        model_int.cls.predictions.decoder.weight.data = proj_mbert_ga["cls.predictions.decoder.weight"]
        model_int.bert.embeddings.extra_projection.weight.data = proj_mbert_ga["bert.embeddings.extra_projection.weight"]
        model_int.bert.embeddings.extra_projection.bias.data = proj_mbert_ga["bert.embeddings.extra_projection.bias"]
        model_int.cls.predictions.transform.dense.weight.data = proj_mbert_ga["cls.predictions.transform.dense.weight"]
        model_int.cls.predictions.transform.dense.bias.data = proj_mbert_ga["cls.predictions.transform.dense.bias"]
        model_int.bert.embeddings.word_embeddings.weight.data = proj_mbert_ga["bert.embeddings.word_embeddings.weight"]
        output_dir = f"""{RUNS_DIR}/lora_acl/ga/{model_name}/{args.embed}/{args.vocab}/{args.train}/150000/train_dense_{train_dense}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""
        for params in model_int.parameters():
            params.requires_grad = True 
        for layer in model_int.bert.embeddings.parameters():
            layer.requires_grad = False
        model_int.bert.embeddings.word_embeddings.weight.requires_grad = False
        model_int.cls.predictions.decoder.weight.requires_grad = False
        model_int.cls.predictions.decoder.bias.requires_grad = False
        model_int.cls.predictions.transform.LayerNorm.weight.requires_grad = False
        model_int.cls.predictions.transform.LayerNorm.bias.requires_grad = False
        model_int.bert.embeddings.extra_projection.weight.requires_grad = False
        model_int.bert.embeddings.extra_projection.bias.requires_grad = False
        if train_dense:
            model_int.cls.predictions.transform.dense.weight.requires_grad = False
            model_int.cls.predictions.transform.dense.bias.requires_grad = False
        trainer = trainmodel(model_int, output_dir, data_collator["ga"], Dataset.from_dict(dataset_train["ga"][50000:200000]), dataset_val["ga"])

        model_int = trainer.model.to(device="cuda")
        del trainer
        torch.cuda.empty_cache()

        model_int.cls.predictions.decoder.bias.data = proj_mbert_cy["cls.predictions.decoder.bias"]
        model_int.cls.predictions.decoder.weight.data = proj_mbert_cy["cls.predictions.decoder.weight"]
        model_int.bert.embeddings.extra_projection.weight.data = proj_mbert_cy["bert.embeddings.extra_projection.weight"]
        model_int.bert.embeddings.extra_projection.bias.data = proj_mbert_cy["bert.embeddings.extra_projection.bias"]
        model_int.cls.predictions.transform.dense.weight.data = proj_mbert_cy["cls.predictions.transform.dense.weight"]
        model_int.cls.predictions.transform.dense.bias.data = proj_mbert_cy["cls.predictions.transform.dense.bias"]
        model_int.bert.embeddings.word_embeddings.weight.data = proj_mbert_cy["bert.embeddings.word_embeddings.weight"]
        output_dir = f"""{RUNS_DIR}/lora_acl/cy/{model_name}/{args.embed}/{args.vocab}/{args.train}/50000/train_dense_{train_dense}/{datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")}"""
        for params in model_int.parameters():
            params.requires_grad = True 
        for layer in model_int.bert.embeddings.parameters():
            layer.requires_grad = False
        model_int.bert.embeddings.word_embeddings.weight.requires_grad = False
        model_int.cls.predictions.decoder.weight.requires_grad = False
        model_int.cls.predictions.decoder.bias.requires_grad = False
        model_int.cls.predictions.transform.LayerNorm.weight.requires_grad = False
        model_int.cls.predictions.transform.LayerNorm.bias.requires_grad = False
        model_int.bert.embeddings.extra_projection.weight.requires_grad = False
        model_int.bert.embeddings.extra_projection.bias.requires_grad = False
        if train_dense:
            model_int.cls.predictions.transform.dense.weight.requires_grad = False
            model_int.cls.predictions.transform.dense.bias.requires_grad = False
        trainer = trainmodel(model_int, output_dir, data_collator["cy"], Dataset.from_dict(dataset_train["cy"][150000:200000]), dataset_val["cy"])


#########################################################
    if not args.lora:
        trainer.save_model(os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}/{args.dsize}/""", f"best_{args.seed}"))
        trainer.model.save_pretrained(os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}/adapter_{args.adapter}/{args.dsize}/""", f"best_{args.seed}/train_dense_{train_dense}/{args.exp_name}/"))
        torch.save(trainer.model, os.path.join(f"""{MODELS_DIR}/projLayer/{ln}/{args.embed}/{args.vocab}/{args.train}/adapter_{args.adapter}/{args.dsize}/best_{args.seed}/train_dense_{train_dense}/{args.exp_name}/model.bin"""))

    else:
        model_res = trainer.model.merge_and_unload()
        # model_res.save_pretrained(os.path.join(output_dir, f"best_{args.seed}"))
        model_res.save_pretrained(os.path.join(f"""{MODELS_DIR}/lora_acl/{ln}/{model_name}/{args.embed}/{args.vocab}/""", f"best_{args.seed}"))



    # The best model has been copied out already, so the per-epoch checkpoints
    # (which are large) can go.
    for fil in os.listdir(output_dir):
        if fil.startswith("check"):
            shutil.rmtree(os.path.join(output_dir, fil))

    


    # dest = "/".join(output_dir.replace("{RUNS_DIR}/lora_acl", "{MODELS_DIR}/lora_acl").split("/")[:-1])
    # shutil.move(output_dir, dest)

if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
